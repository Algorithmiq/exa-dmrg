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
    """Checks whether a CASSCF/CASCI run converged or was trapped. Collective above one rank.

    The checks, by name: ``macro`` and ``solver`` (the convergence flags; ``solver`` is n/a when
    ``e_conv == 0``), ``orb_grad`` (``|mc.get_grad()|``; n/a for UCASSCF and CASCI), ``s2``
    (<S^2> against the target, by multiplicity step), ``rdm`` (`rdm_energy_residual`; does not
    detect a trap), ``dw`` (information only) and ``reseed`` (one DMRG run per seed).

    Args:
        mc: a finished CASSCF or CASCI object with a `DMRGCI` solver.
        reseed: False; True for four seeds; an int for that many (at most six); or the seeds.
        verbose: print the table.

    Returns:
        A dict with ``verdict``, ``failed`` (names of failed checks), ``energy``, ``dw``,
        ``checks`` (name -> status, value, note) and ``reseed_energy`` (None without reseed).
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
        else "suspect: " + ", ".join(failed)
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
            "e_conv is off, so the flag is always True",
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
            "threshold %.1e; does not detect trapping" % tol,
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
    """Re-solves from other seeds. Returns (check entry, lowest energy found or None).

    A lower energy from any seed shows the run was trapped; none found shows nothing.
    """
    seeds = _reseed_seeds(sol, reseed)
    results = [(s, _reseed_energy(mc, s, log)) for s in seeds]
    results = [(s, e) for s, e in results if e is not None]
    if not results:
        return ("reseed", "n/a", "-", "could not re-solve"), None

    best_seed, e_reseed = min(results, key=lambda se: se[1])
    gap = mc.e_tot - e_reseed
    note = (
        "seed %d found a lower energy: this run is trapped" % best_seed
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
    """Prints the table."""
    log.note("")
    log.note("convergence analysis  (E = %.12f)", mc.e_tot)
    log.note("  %-9s %-5s %-14s %s", "check", "", "value", "note")
    for name, status, value, note in checks:
        log.note("  %-9s %-5s %-14s %s", name, status, value, note)
    log.note("  -> %s", verdict)
    if not failed:
        log.note("  A clean report is evidence, not proof: a trapped run reports every")
        log.note("  sign of health. Only reseed=True can conclude.")


def _reseed_seeds(sol: DMRGCI, reseed: Reseed) -> list[int]:
    """Which warm-up seeds to probe: a spread over the range, or the seeds given.

    ``True`` gives four, an int ``N`` the first ``N`` of six, a list itself. Seeds are clamped to
    4..``max_bond``, and the run's own seed and repeats are dropped.
    """
    M = int(sol.max_bond)
    if isinstance(reseed, Sequence):
        want = [int(s) for s in reseed]
    else:
        spread = [8, M // 4, M // 2, M, M // 8, 16]
        if reseed is not True and int(reseed) > len(spread):
            raise ValueError(
                f"reseed: an int gives at most {len(spread)} seeds; pass a list for more"
            )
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
    """Re-solves the active space at one warm-up seed on a new solver; None if it fails.

    A new solver, so the caller's retained state survives. Only the seed differs: the probe runs
    in the run's own order (``sol._order``) and without ``ci_guess``, which would replace the
    warm-up.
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
        # The symmetry, target spin, noise, execution options and distribution of the run.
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
