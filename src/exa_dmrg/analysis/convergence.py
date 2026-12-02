# Copyright 2026 Algorithmiq
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``analyze_convergence``: did a DMRG-CASSCF/CASCI run converge, or did it stop somewhere?

A sweep can settle on a non-global fixed point and report every sign of health, so a clean
report is evidence; only a lower energy from another seed is proof.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pyscf.lib import logger

from exa_dmrg.pyscf.fcisolver import DMRGCI, CASObject
from exa_dmrg.pyscf.spin import spin_square

from .residual import rdm_energy_residual

if TYPE_CHECKING:
    from pyscf.lib.logger import Logger

# One row of the convergence table: (name, status, value, note), all preformatted.
CheckEntry = tuple[str, str, str, str]
# `True` for the default four-seed spread, `N` for N of them, or the seeds themselves.
Reseed = bool | int | Sequence[int]

__all__ = ["analyze_convergence"]


def analyze_convergence(
    mc: CASObject, reseed: Reseed = False, verbose: bool = True
) -> dict[str, Any]:
    """Did this CASSCF/CASCI actually converge, or did it stop somewhere? Returns a dict.

    A trapped run reports every sign of health — converged flags, dw == 0, correct ⟨S²⟩, RDMs
    that reconstruct the energy — because they describe the state it actually found.
    So a clean report here is evidence, never proof. The only proof is disagreement, which is
    what ``reseed`` buys: a lower energy from another seed means this run was trapped.

    ``macro`` / ``solver``  the convergence flags; ``solver`` is vacuous when ``e_conv == 0``.
    ``orb_grad``  ``‖mc.get_grad()‖``, dw-aware threshold. Absent for UCASSCF and CASCI.
    ``s2``  the best oracle-free trap detector: many traps are a different spin state.
            Compared by multiplicity step, since a UHF reference is legitimately contaminated.
    ``rdm``  the energy-reconstruction invariant. Catches retained-state bugs, not trapping.
    ``dw``  context only: 0 is the signature of an exact answer AND of a trapped one.
    ``reseed``  opt-in and conclusive. One full DMRG run per seed.

    Known blind spot: on OH/6-31G CAS(6,7) at M = 32 every check passes and the seeds that
    reach the global state are above the bond dimension, so ``reseed`` cannot conclude either.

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
    verdict = (
        "no evidence of trapping or non-convergence"
        if not failed
        else "SUSPECT: " + ", ".join(failed)
    )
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


def _static_checks(
    mc: CASObject, sol: DMRGCI, last: dict[str, Any], dw: float
) -> list[CheckEntry]:
    """The checks that read the finished run. Returns (name, status, value, note) entries."""
    checks = []

    def add(name: str, status: str, value: str, note: str = "") -> None:
        checks.append((name, status, value, note))

    add(
        "macro",
        "ok" if getattr(mc, "converged", True) else "FAIL",
        str(bool(getattr(mc, "converged", True))),
        ""
        if getattr(mc, "converged", True)
        else "the optimizer stopped without converging",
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
        add(
            "solver",
            "n/a",
            "True (vacuous)",
            "e_conv is off, so the flag is True unconditionally and means nothing",
        )

    if not hasattr(mc, "get_grad"):
        add("orb_grad", "n/a", "-", "no get_grad (UCASSCF upstream, or a CASCI object)")
    else:
        try:
            gnorm = float(np.linalg.norm(mc.get_grad()))
            tol = max(1e-4, 50.0 * dw)
            add(
                "orb_grad",
                "ok" if gnorm < tol else "FAIL",
                "%.3e" % gnorm,
                "threshold %.1e (dw-aware)" % tol,
            )
        except Exception as exc:  # noqa: BLE001 -- a check that cannot run is reported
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
                % (
                    want,
                    label,
                    s_meas,
                    s_ref,
                    "  <-- a different spin state" if steps >= 0.5 else "",
                ),
            )
    except Exception as exc:  # noqa: BLE001 -- a check that cannot run is reported
        add("s2", "n/a", "-", "not measurable: %s" % exc)

    try:
        res = rdm_energy_residual(mc)
        tol = max(1e-9, 50.0 * dw)  # dw-aware, as above
        add(
            "rdm",
            "ok" if res < tol else "FAIL",
            "%.3e" % res,
            "threshold %.1e; does NOT detect trapping" % tol,
        )
    except Exception as exc:  # noqa: BLE001 -- a check that cannot run is reported
        add("rdm", "n/a", "-", "not computable: %s" % exc)

    add(
        "dw", "info", "%.3e" % dw, "not capacity-limited" if dw == 0.0 else "truncating"
    )
    return checks


def _reseed_check(
    mc: CASObject, sol: DMRGCI, reseed: Reseed, log: Logger
) -> tuple[CheckEntry, float | None]:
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
        else "no lower state among seeds %s (evidence, not proof)"
        % ([s for s, _ in results],)
    )
    return ("reseed", "FAIL" if gap > 1e-8 else "ok", "%+.3e" % gap, note), e_reseed


def _report(
    log: Logger,
    mc: CASObject,
    checks: list[CheckEntry],
    verdict: str,
    failed: list[str],
) -> None:
    """Print the table. Diagnostic output only — nothing here feeds the returned dict."""
    log.note("")
    log.note("convergence analysis  (E = %.12f)", mc.e_tot)
    log.note("  %-9s %-5s %-14s %s", "check", "", "value", "note")
    for name, status, value, note in checks:
        log.note("  %-9s %-5s %-14s %s", name, status, value, note)
    log.note("  -> %s", verdict)
    if not failed:
        log.note("  A clean report is EVIDENCE, not proof: a trapped run reports every")
        log.note("  sign of health. Only reseed=True can conclude.")


def _reseed_seeds(sol: DMRGCI, reseed: Reseed) -> list[int]:
    """Which warm-up seeds to probe. ``True`` → a default spread, ``N`` → N of them, list → as is.

    The seed mostly decides which fixed point a sweep settles into — up to 79 mHa apart at fixed
    bond dimension, same code, same integrals — and its effect is neither monotone nor ordered,
    so the useful probe is a spread across the range. The seeds that reach the global state can
    be disjoint between two molecules ({8, 16} on one, {56, 64, max} on the other), which is why
    nothing smaller is worth running. Seeds above ``max_bond`` are dropped: the warm-up cannot
    exceed the target.
    """
    M = int(sol.max_bond)
    if isinstance(reseed, Sequence):
        want = [int(s) for s in reseed]
    else:
        # True keeps the default four-seed spread; an integer asks for that many seeds, not one
        # more.
        spread = [8, M // 4, M // 2, M, M // 8, 16]
        want = spread[:4] if reseed is True else spread[: max(1, int(reseed))]
    # the run's own seed: warmup_bond = 0 means max_bond
    cur = int(getattr(sol, "warmup_bond", 0) or M)
    out = []
    for w in want:
        s = max(4, min(int(w), M))
        if s != cur and s not in out:
            out.append(s)
    return out


def _reseed_energy(mc: CASObject, seed: int, log: Logger) -> float | None:
    """Re-solve the same active space at one warm-up seed, on a FRESH solver.

    Fresh because the session holds at most one MPS: re-running on ``mc.fcisolver`` would
    replace the retained state the caller is analysing, and every RDM cached from it.

    The seed must be the ONLY thing that differs. The chain order is therefore frozen to the
    permutation the run itself used (``sol._order``), passed to the probe as an explicit
    ``reorder`` — a probe that re-derived its own order, or ran in the caller's, would be
    answering a different question. On stretched N2/STO-3G CAS(6,6) at M = 12 with ``reorder =
    'fiedler'``, the run traps 13.6 mHa above what its own order reaches at seed 4, while the
    caller-order probes are ~24 mHa worse than the run across every seed and so can never
    undercut it — the check reports "no lower state" and the trap goes unseen. Both directions
    are wrong, this one silently.

    ``ci_guess`` is deliberately NOT inherited: a CI trial REPLACES the warm-up, so every probe
    would build the same chain and the spread would be vacuous.
    """
    sol = mc.fcisolver
    try:
        probe = DMRGCI(
            getattr(mc, "mol", None),
            max_bond=sol.max_bond,
            e_conv=sol.e_conv,
            n_sweeps=sol.n_sweeps,
        )
        probe.verbose = 0
        probe.warmup_bond = seed
        probe.tuning = dict(sol.tuning)
        probe.comm = sol.comm
        # The symmetry, the target spin, the noise schedule, the execution options and the
        # distribution come across too, or the probe is not measuring the same run:
        # another card, or out of core when the run was in memory, is a different measurement.
        for k in (
            "sym",
            "spin",
            "noise",
            "gpu",
            "ooc",
            "n_threads",
            "gpu_device",
            "scratch_dir",
            "distribution",
            "dist2d_cols",
        ):
            setattr(probe, k, getattr(sol, k))
        order = getattr(sol, "_order", None)
        if order is not None:
            probe.reorder = [int(i) for i in order]
        h1e, ecore = mc.get_h1eff()
        eri = mc.get_h2eff()
        e = probe.kernel(h1e, eri, mc.ncas, mc.nelecas, ecore=ecore)[0]
        probe.cleanup()
        log.info("reseed probe: warmup_bond = %-5d E = %.12f", seed, e)
        return float(e)
    except Exception as exc:  # noqa: BLE001 -- a failed probe only loses its suggestion
        log.warn("reseed probe (seed %s) failed: %s", seed, exc)
        return None
