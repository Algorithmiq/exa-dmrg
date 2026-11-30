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

"""Is this DMRG run converged, or is it stuck? — a bond-dimension convergence harness.

Why this exists. Every other example in this directory pins `max_bond` at or above
`4**(ncas//2)`, where the MPS can represent the full CI space exactly: the discarded weight
is 0, the energy is the FCI energy, and two sweeps converge it. That regime is comfortable
and completely uninformative — it exercises DMRG as an expensive exact diagonalization.
Real active spaces are *always* truncated, and truncation is where the two failure modes
live:

  1. Truncation error — the honest one. `dw > 0`, the energy is above the exact one by
     O(dw), and both shrink as `M` grows. This is a controlled approximation and it is what
     the dw-extrapolation below is for.
  2. Trapping — the dishonest one. Two-site DMRG run without noise has fixed
     points of the alternating optimization that are not the global minimum. The sweep
     converges, `dw` goes to 0, `converged()` returns True, and the energy is simply wrong.
     `dw == 0` does not imply you found the ground state (repo issue #5).

Mode 2 is invisible from inside a single run: every diagnostic the engine reports looks
healthy. It only shows up as a *shape* across bond dimensions — a ladder that stalls on a
plateau, or is non-monotone, or hits `dw ~ 0` at an energy above what a larger `M` finds.
So the ladder is the diagnostic, and this script runs it.

What it is for. The engine now has an escaping mechanism — the `noise` schedule — and the
question a ladder answers is "does it actually escape?", which is a comparison between two
ladders. That question outlives any one method, so:

  * strategies live in `STRATEGIES`, one function each, and a new one is ~10 lines;
  * `--json` writes the full record so a later run can be diffed against a baseline;
  * `--baseline` prints that diff, per bond dimension, so a method that improves the
    plateau is distinguishable from one that just moves noise around.

The biggest lever is `warmup_bond`, and it moves the trap rather than removing it. `DMRGCI`
defaults it to 0, which the engine reads as "seed the warm-up at `max_bond`": the sweep is
handed the full variational manifold from the first bond and can settle into a stationary
point of it. A different seed finds a different fixed point, and the spread is large — at
M = 64, sweeping the seed across 8, 16, 24, 32, 40, 48, 56, 64, max_bond:

    N2/STO-3G  CAS(6,6) r=2.0   clean at 8, 16 only; everything else +5.41e-02, <S^2> = 12
    OH/6-31G   CAS(7,6)         clean at 56, 64, max only; 8-48 give +2.64e-03
    N2/ccpVDZ CAS(10,10) r=2.0  NO clean seed; best 48 at +3.31e-03, max at +7.73e-02

The first two have disjoint clean sets, so there is no seed value — and no seed rule — that
is safe in general. Sweeping `--warmup` is therefore a *diagnostic*: if two seeds disagree,
the higher energy is trapped; if they agree, that is evidence. The `cold` (seed = max_bond)
and `warm` (seed = `--warmup`) strategies are that comparison, and it is the default output.
A real fix needs an escape mechanism rather than a different starting point: that is the
`noise` schedule (`compute(..., noise=[...])`), which is a strategy worth adding here.

The `ramp` strategy is a second candidate: it projects the retained MPS up the ladder
(`project()`) instead of starting fresh at each `M`. It cuts both ways, measured with
this script:

    n2-sto3g-stretch   cold traps at M >= 24 (+5.4e-02, dw = 0); ramp is monotone and
                       reaches exact CI. Ramping escapes.
    n2-ccpvdz-stretch  cold M=256 is exact; ramping 32 -> ... -> 256 ends 77 mHa high at
                       dw = 0. Ramping locks the trap in.

Same knob, opposite sign, and no way to tell which you got without running both ladders.
That is the kind of thing this harness exists to make legible rather than surprising.

One caveat on `--baseline`. Both strategies inside a single invocation share one active-space
Hamiltonian, so they are exactly comparable. Across invocations they are not quite:
`mc.get_h1eff()` is not byte-reproducible for a fixed `mf` (the core-energy contraction
reduces in a thread-dependent order), and on a cell that traps, a last-bit difference in the
integrals is enough to change which minimum a small-`M` rung falls into — rerunning the cold
ladder above moved M=4 by 7e-02. The engine itself is bit-deterministic; this is upstream of
it. So read a baseline diff for changes much larger than the ladder's own scatter, and take
a small-`M` wobble on a trapped cell as noise unless it reproduces.

Run in the project environment (`just build` first), GPU required — the engine is GPU-only:

    uv run python -u examples/compop/convergence_ladder.py
    uv run python -u examples/compop/convergence_ladder.py \
        --system n2-ccpvdz-stretch --ladder 16,24,32,48,64,96,128,256 \
        --strategies cold,ramp --json before.json
    # ... change something (a noise schedule, a new strategy), then ...
    uv run python -u examples/compop/convergence_ladder.py \
        --system n2-ccpvdz-stretch --baseline before.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
from pyscf import ao2mo, fci, gto, mcscf, scf

from exa_dmrg._engine import _import_compop
from exa_dmrg.scf import DMRGCI

# --------------------------------------------------------------------------- systems
#
# Each entry is (atom, basis, ncas, nelecas, spin). The stretched cells are the interesting
# ones: strong correlation is what makes the MPS actually truncate at reachable M, and it is
# also what produces the plateaus. An equilibrium closed-shell cell converges so fast that
# the ladder is flat from the second rung and tells you nothing.

SYSTEMS = {
    "n2-sto3g": {
        "atom": "N 0 0 0; N 0 0 1.1",
        "basis": "sto-3g",
        "ncas": 6,
        "nelecas": 6,
        "spin": 0,
        "doc": "equilibrium N2, ceiling 64 — the easy control; converges by M=16",
    },
    "n2-sto3g-stretch": {
        "atom": "N 0 0 0; N 0 0 2.0",
        "basis": "sto-3g",
        "ncas": 6,
        "nelecas": 6,
        "spin": 0,
        "doc": "stretched N2, ceiling 64 — same size, genuinely correlated",
    },
    "n2-ccpvdz-stretch": {
        "atom": "N 0 0 0; N 0 0 2.0",
        "basis": "cc-pvdz",
        "ncas": 10,
        "nelecas": 10,
        "spin": 0,
        "doc": "stretched N2 CAS(10,10), ceiling 1024 — the issue #5 cell; the plateau below "
        "M ~ 64 is the trap, and M >= 256 is clean",
    },
    "h2o-631g": {
        "atom": "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
        "basis": "6-31g",
        "ncas": 8,
        "nelecas": 8,
        "spin": 0,
        "doc": "H2O CAS(8,8), ceiling 256",
    },
}

DEFAULT_LADDERS = {
    6: "4,6,8,12,16,24,32,64",
    8: "8,12,16,24,32,48,64,256",
    10: "16,24,32,48,64,96,128,256",
}


def build(system, verbose=0):
    """Molecule -> RHF -> the ACTIVE-SPACE Hamiltonian, computed exactly once.

    Once, deliberately: `mc.get_h1eff()` is not byte-reproducible for a fixed `mf` (the
    core-energy contraction reduces in a thread-dependent order), so re-deriving it per rung
    would put every rung on a slightly different Hamiltonian and put noise into exactly the
    differences this script is trying to read.
    """
    spec = SYSTEMS[system]
    mol = gto.M(
        atom=spec["atom"], basis=spec["basis"], spin=spec["spin"], verbose=verbose
    )
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, spec["ncas"], spec["nelecas"])
    mc.verbose = 0
    h1e, ecore = mc.get_h1eff()
    eri = mc.get_h2eff()
    return {
        "spec": spec,
        "mol": mol,
        "mf": mf,
        "ncas": spec["ncas"],
        "nelecas": mc.nelecas,
        "h1e": np.ascontiguousarray(h1e),
        "eri": eri,
        "ecore": float(ecore),
        "eri1": np.ascontiguousarray(ao2mo.restore(1, eri, spec["ncas"])),
        "ceiling": 4 ** (spec["ncas"] // 2),
    }


def exact_energy(case, max_ceiling=4096):
    """Exact CI on the SAME active-space Hamiltonian, or None when it is out of reach.

    Not required — everything below except the `dE` column works without it, which is the
    point: at production active-space sizes there is no oracle, and a convergence check that
    needs one is useless there.
    """
    if case["ceiling"] > max_ceiling:
        return None
    return float(
        fci.direct_spin1.kernel(
            case["h1e"], case["eri"], case["ncas"], case["nelecas"], ecore=case["ecore"]
        )[0]
    )


# ------------------------------------------------------------------- oracle-free residual


def rdm_residual(case, energy, dm1, dm2):
    """|E_reconstructed - E| from the measured RDMs.

    `Sum h.gamma + 1/2 Sum g.Gamma + ecore == E` is an engine invariant (docs/content/docs/api.mdx). It
    needs no reference wavefunction, so unlike the `dE` column it stays available at sizes
    where no exact answer exists. A truncated MPS is only self-consistent to O(dw), so the
    number to watch is the RATIO to dw: a few times dw is ordinary truncation, and a
    Ha-scale residual at dw ~ 0 is a defect.
    """
    e_rec = (
        np.einsum("pq,pq->", case["h1e"], dm1)
        + 0.5 * np.einsum("pqrs,pqrs->", case["eri1"], dm2)
        + case["ecore"]
    )
    return float(abs(e_rec - energy))


def record(max_bond, energy, dw, sweeps, converged, s2, residual, seconds):
    """One rung of a ladder: everything worth keeping about a single solve."""
    return {
        "max_bond": int(max_bond),
        "energy": float(energy),
        "dw": float(dw or 0.0),
        "sweeps": int(sweeps),
        "converged": bool(converged),
        "s2": float(s2),
        "residual": float(residual),
        "seconds": round(seconds, 1),
    }


# ---------------------------------------------------------------------- the strategies
#
# Signature: (case, ladder, opts) -> list of per-rung records. Add an escaping method here.


def _fresh_ladder(case, ladder, opts, warmup_bond):
    """A fresh, independent run at each bond dimension, at a given warm-up seed dimension.

    Independent on purpose: no rung can inherit another rung's trap, so anything the ladder
    shows is a property of the (system, M, warm-up) triple rather than of the schedule.
    `warmup_bond = 0` means "seed the warm-up at max_bond", which is the `DMRGCI` default.
    """
    out = []
    for max_bond in ladder:
        sol = DMRGCI(
            case["mol"],
            max_bond=max_bond,
            e_conv=opts.e_conv,
            n_sweeps=opts.sweeps,
            warmup_bond=(min(warmup_bond, max_bond) if warmup_bond else 0),
        )
        sol.verbose = 0
        if opts.n_threads:
            sol.n_threads = opts.n_threads
        t0 = time.time()
        e, token = sol.kernel(
            case["h1e"], case["eri"], case["ncas"], case["nelecas"], ecore=case["ecore"]
        )
        seconds = time.time() - t0
        dm1, dm2 = sol.make_rdm12(token, case["ncas"], case["nelecas"])
        out.append(
            record(
                max_bond,
                e,
                sol.discarded_weight(),
                sol.sweeps_done(),
                sol.converged,
                sol.spin_square(token, case["ncas"], case["nelecas"])[0],
                rdm_residual(case, e, dm1, dm2),
                seconds,
            )
        )
        sol.cleanup()
    return out


def strategy_cold(case, ladder, opts):
    """`warmup_bond = 0` = seed at max_bond — the `DMRGCI` default, and the reference ladder.

    Seeding the warm-up at the full target bond dimension gives the sweep the whole
    variational manifold from the very first bond, and on a strongly correlated cell it can
    settle into a stationary point of that manifold that is not the ground state. Nothing
    later in the run perturbs it out: dw goes to 0, |dE| goes to 0, `converged()` says True.
    It is the default because no other seed is reliably better — see the module docstring —
    not because it is safe.
    """
    return _fresh_ladder(case, ladder, opts, 0)


def strategy_warm(case, ladder, opts):
    """`warmup_bond = --warmup` — the same runs with a REDUCED warm-up seed.

    This is the second opinion, not the right answer. On stretched N2/STO-3G CAS(6,6) at
    M = 64 a seed of 16 is exact where seeding at max_bond is +5.41e-02 in a septet; on
    OH/6-31G CAS(7,6) at the same M it is the other way round, 16 being +2.64e-03 and
    max_bond exact. Neither is the safe choice, so what this buys is a DISAGREEMENT: two
    seeds that give different energies prove the higher one is trapped, and two that agree
    are the cheapest evidence available that neither is.

    Try more than one `--warmup` when it matters. Nothing here guarantees the minimum over a
    handful of seeds is the ground state — on CAS(10,10) at M = 64 every seed tried was
    trapped, the best still +3.31e-03 — it only ever gives an upper bound that is no worse.
    """
    return _fresh_ladder(case, ladder, opts, opts.warmup or 16)


def strategy_ramp(case, ladder, opts):
    """One session climbing the ladder: solve at ladder[0], then `project()` up each rung.

    Cheap — every rung after the first resumes from the retained MPS with no warm-up — and
    the obvious thing to reach for. It is also a genuine hazard: a state trapped at a low
    `M` is a *good starting guess* for the same trap at a higher one, so ramping can carry a
    local minimum all the way to a bond dimension where a cold start finds the right answer.
    Measured on n2-ccpvdz-stretch: cold M=256 is exact, while 32 -> ... -> 256 ends 77 mHa
    high at dw = 0. Read the two ladders side by side; do not assume the cheap one is safe.

    This goes through the raw `_core` session, which is where `project()` lives and
    deliberately stays. A `DMRGCI.project()` cannot be made safe: the solver holds no
    reference to the `mcscf.CASCI` that owns it, so projecting would leave `mc.e_tot` and
    `mc.ci` describing the pre-projection state while `make_rdm*` returns the projected one —
    measured at 35.5 mHa apart on N2/cc-pVDZ CAS(8,8), 16 -> 64. Driving the session is also
    the only way a ladder stays on ONE Hamiltonian, since `mc.get_h1eff()` is not
    byte-reproducible.
    """
    q = _import_compop()
    na, nb = case["nelecas"]
    kw = {"gpu": True}
    if opts.n_threads:
        kw["n_threads"] = opts.n_threads
    drv = q.Dmrg(case["h1e"], case["eri1"], case["ecore"], na + nb, na - nb, **kw)
    out = []
    try:
        for i, max_bond in enumerate(ladder):
            t0 = time.time()
            if i == 0:
                e, dw = drv.compute(max_bond, opts.sweeps, e_conv=opts.e_conv)
            else:
                e, dw = drv.project(max_bond, opts.sweeps, e_conv=opts.e_conv)
            seconds = time.time() - t0
            dm1a, dm1b = drv.make_rdm1()
            dm2aa, dm2ab, dm2bb = drv.make_rdm2()
            dm1, dm2 = dm1a + dm1b, dm2aa + dm2bb + dm2ab + dm2ab.transpose(2, 3, 0, 1)
            out.append(
                record(
                    max_bond,
                    e,
                    dw,
                    drv.sweeps_done(),
                    drv.converged(),
                    drv.measure_s2(),
                    rdm_residual(case, e, dm1, dm2),
                    seconds,
                )
            )
    finally:
        drv.cleanup()
    return out


STRATEGIES = {"cold": strategy_cold, "warm": strategy_warm, "ramp": strategy_ramp}


# ------------------------------------------------------------------------- diagnostics


def extrapolate(rungs, n_points=4):
    """Standard DMRG dw-extrapolation: least-squares E vs dw over the last few rungs.

    E(dw) is asymptotically linear, so the intercept estimates E(dw -> 0) and
    `E_last - E_intercept` is the usual error bar on the largest-M energy.

    IT IS ONLY VALID IN THE ASYMPTOTIC REGIME, and the preconditions are checked rather than
    assumed, because a bad fit here does not look bad — it prints a plausible number to 12
    digits. Two ways to leave that regime, both of which happen on real ladders:

      * `dw` not decreasing with M. Below the asymptotic regime a bigger `M` can discard
        MORE weight (it has more small singular values to throw away), so `dw` rises while
        the energy falls. Fitting that gives the wrong sign entirely — on N2/STO-3G CAS(6,6)
        over M = 4, 8, 16 the intercept comes out 2.5e-01 BELOW the exact energy.
      * a flat tail. Once two rungs share an energy at two different `dw`, the fit runs a
        line through them and the intercept overshoots by roughly the last interval.

    Returns `(result, reason)`; exactly one is None.
    """
    pts = [r for r in rungs if r["dw"] > 0][-n_points:]
    if len(pts) < 3:
        return None, "fewer than 3 rungs with dw > 0 — nothing to fit"
    if abs(pts[-1]["energy"] - pts[-2]["energy"]) < 1e-10:
        return None, (
            "the tail is flat (the last two rungs share an energy), so there is "
            "nothing left to extrapolate — the ladder either converged, in which "
            "case use the energy, or is on a plateau, in which case fix that first"
        )
    dw = np.array([r["dw"] for r in pts])
    e = np.array([r["energy"] for r in pts])
    if np.any(np.diff(dw) >= 0):
        return None, (
            "dw does not decrease along the fitted rungs (%s), so this ladder is "
            "not in the asymptotic regime and a linear E-vs-dw fit is meaningless "
            "here. Extend the ladder upward until dw falls monotonically."
            % ", ".join("M=%d:%.1e" % (r["max_bond"], r["dw"]) for r in pts)
        )
    slope, intercept = np.polyfit(dw, e, 1)
    if slope <= 0:
        return None, (
            "the fit slope is %+.3e; E must RISE with discarded weight, so a "
            "non-positive slope means the rungs are not tracing truncation error"
            % slope
        )
    return {
        "e_extrap": float(intercept),
        "slope": float(slope),
        "error_bar": float(rungs[-1]["energy"] - intercept),
        "n_points": len(pts),
    }, None


def verdict(rungs, trap_dw=1e-10, trap_de=1e-6):
    """Shape-level checks on one ladder. Returns a list of (level, message)."""
    out = []
    best = min(r["energy"] for r in rungs)

    rises = [
        (a, b)
        for a, b in itertools.pairwise(rungs)
        if b["energy"] > a["energy"] + 1e-12
    ]
    if rises:
        out.append(
            (
                "BAD",
                "non-monotone: %s. E(M) is variational at fixed sweeps, so a "
                "rise means the larger-M run converged to a WORSE state — a "
                "trap, not truncation error."
                % ", ".join(
                    "M %d -> %d rises %+.2e"
                    % (a["max_bond"], b["max_bond"], b["energy"] - a["energy"])
                    for a, b in rises
                ),
            )
        )

    stuck = [r for r in rungs if r["dw"] < trap_dw and r["energy"] > best + trap_de]
    if stuck:
        out.append(
            (
                "BAD",
                "trapped: %s report dw < %g (nothing discarded, so the MPS is "
                "exact in its own basis) yet sit above the best energy found. "
                "This is issue #5: a converged fixed point of the two-site sweep "
                "that is not the ground state. No amount of extra sweeping or "
                "tighter e_conv fixes it — the sweep is already stationary."
                % (
                    ", ".join(
                        "M=%d (+%.2e)" % (r["max_bond"], r["energy"] - best)
                        for r in stuck
                    ),
                    trap_dw,
                ),
            )
        )

    plateau = [
        (a, b)
        for a, b in itertools.pairwise(rungs)
        if abs(b["energy"] - a["energy"]) < trap_de
        and b["dw"] > trap_dw
        and b["energy"] > best + trap_de
    ]
    if plateau:
        out.append(
            (
                "WARN",
                "plateau at %s: the energy stops moving while dw is still "
                "finite. Truncation error that is not shrinking with M is the "
                "signature of a partly-trapped ladder."
                % ", ".join("M=%d" % b["max_bond"] for _, b in plateau),
            )
        )

    unconverged = [r for r in rungs if not r["converged"]]
    if unconverged:
        out.append(
            (
                "WARN",
                "sweep cap bound at M = %s — e_conv was never met, so these "
                "rungs are cut off mid-convergence and their energies are not "
                "comparable to the others. Raise n_sweeps."
                % ", ".join(str(r["max_bond"]) for r in unconverged),
            )
        )

    # <S^2> across the ladder. The engine is SZ-only, so a 2Sz = 0 run may legitimately land
    # on any of S = 0, 1, 2, ... and there is no single right value to check against. But
    # every rung approximates the SAME state, so rungs in different spin sectors cannot all
    # be right. This is the only detector here that needs no reference energy, which makes it
    # the one that still works at production sizes — and it tracks trap severity exactly:
    # stretched N2/STO-3G CAS(6,6) at M=64 gives <S^2> = 12.0 (septet) trapped, 2.0 (triplet)
    # partly trapped, 0.0 escaped, for a 54 mHa / 6.8 mHa / 0 error respectively.
    spins = [r["s2"] for r in rungs]
    if max(spins) - min(spins) > 0.1:
        out.append(
            (
                "BAD",
                "the total spin is not consistent along the ladder: %s. Every "
                "rung approximates the same state, so rungs in different spin "
                "sectors cannot all be right. This detector needs no reference "
                "energy, so it is the one to trust at sizes where nothing can be "
                "compared — try a smaller --warmup."
                % ", ".join(
                    "M=%d:<S^2>=%.3f" % (r["max_bond"], r["s2"]) for r in rungs
                ),
            )
        )

    bad_resid = [r for r in rungs if r["residual"] > max(1e-9, 50.0 * r["dw"])]
    if bad_resid:
        out.append(
            (
                "BAD",
                "RDM energy-reconstruction invariant violated at M = %s "
                "(residual >> 50*dw). The measured RDMs do not reproduce the "
                "reported energy; that is a measurement defect, not a "
                "convergence one." % ", ".join(str(r["max_bond"]) for r in bad_resid),
            )
        )

    if not out:
        out.append(
            (
                "OK",
                (
                    "monotone, one spin sector, the RDM invariant holds, and no rung "
                    "was cut off by the sweep cap. Nothing here says the ladder is "
                    "long enough — read the extrapolation line for that."
                ),
            )
        )
    return out


# ------------------------------------------------------------------------------ report


def print_ladder(name, rungs, e_exact):
    print("\n  %s" % name)
    head = "    %5s  %-20s %-12s %-10s %4s %-5s %-9s %-8s %6s"
    print(
        head
        % ("M", "E", "dE vs exact", "dw", "swp", "conv", "resid", "resid/dw", "sec")
    )
    for r in rungs:
        de = (
            "%+.3e" % (r["energy"] - e_exact) if e_exact is not None else "     --     "
        )
        ratio = ("%8.1f" % (r["residual"] / r["dw"])) if r["dw"] > 0 else "     inf"
        print(
            head
            % (
                r["max_bond"],
                "%.12f" % r["energy"],
                de,
                "%.3e" % r["dw"],
                r["sweeps"],
                r["converged"],
                "%.2e" % r["residual"],
                ratio,
                "%.1f" % r["seconds"],
            )
        )
    for level, msg in verdict(rungs):
        print("    [%s] %s" % (level, msg))
    ext, why = extrapolate(rungs)
    if ext:
        line = (
            "    dw-extrapolated E(dw->0) = %.12f  (error bar on M=%d: %+.2e, %d points)"
            % (
                ext["e_extrap"],
                rungs[-1]["max_bond"],
                ext["error_bar"],
                ext["n_points"],
            )
        )
        if e_exact is not None:
            line += "  [exact: %+.2e]" % (ext["e_extrap"] - e_exact)
        print(line)
    else:
        print("    no dw-extrapolation: %s" % why)


def print_diff(name, rungs, baseline):
    """Per-rung change against a saved run — the "did the escaping method work?" view."""
    old = {r["max_bond"]: r for r in baseline.get(name, [])}
    if not old:
        return
    print("    vs baseline:")
    for r in rungs:
        b = old.get(r["max_bond"])
        if b is None:
            print("      M=%-5d (new rung)" % r["max_bond"])
            continue
        d = r["energy"] - b["energy"]
        tag = "BETTER" if d < -1e-9 else ("WORSE" if d > 1e-9 else "same  ")
        print(
            "      M=%-5d %s  dE %+.3e   dw %.2e -> %.2e   %.1fs -> %.1fs"
            % (r["max_bond"], tag, d, b["dw"], r["dw"], b["seconds"], r["seconds"])
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--system", default="n2-sto3g-stretch", choices=sorted(SYSTEMS))
    p.add_argument("--ladder", default=None, help="comma-separated bond dimensions")
    p.add_argument(
        "--strategies",
        default="cold,warm",
        help="comma-separated: %s" % ",".join(sorted(STRATEGIES)),
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=16,
        help="warm-up seed dimension for the `warm` strategy (capped at each "
        "rung`s max_bond). `cold` always seeds at max_bond.",
    )
    p.add_argument("--sweeps", type=int, default=30, help="MAXIMUM sweeps per rung")
    p.add_argument(
        "--e-conv", type=float, default=1e-9, help="what should stop each rung"
    )
    p.add_argument("--n-threads", type=int, default=None)
    p.add_argument(
        "--no-exact", action="store_true", help="skip the exact CI reference"
    )
    p.add_argument("--json", default=None, help="write the full record here")
    p.add_argument(
        "--baseline", default=None, help="diff against a previous --json file"
    )
    args = p.parse_args(argv)

    case = build(args.system)
    ladder = [int(x) for x in (args.ladder or DEFAULT_LADDERS[case["ncas"]]).split(",")]
    e_exact = None if args.no_exact else exact_energy(case)

    print("system   %s  (%s)" % (args.system, case["spec"]["doc"]))
    print(
        "CAS(%d,%d)  exact-CI bond-dimension ceiling 4**%d = %d"
        % (sum(case["nelecas"]), case["ncas"], case["ncas"] // 2, case["ceiling"])
    )
    print("ladder   %s" % ladder)
    over = [M for M in ladder if case["ceiling"] <= M]
    if over:
        print(
            "         (M >= %d is AT OR ABOVE the ceiling: those rungs are exact CI, dw = 0 "
            "by construction, and prove nothing about truncation)" % case["ceiling"]
        )
    print(
        "exact CI %s"
        % (
            "%.12f" % e_exact
            if e_exact is not None
            else "skipped — no oracle at this size, which is the normal case"
        )
    )

    baseline = {}
    if args.baseline:
        with open(args.baseline) as fh:
            saved = json.load(fh)
        # Refuse a cross-system diff rather than print a Hartree-scale "regression": the
        # numbers line up column-for-column and look like a catastrophic result.
        if saved.get("system") != args.system:
            p.error(
                "--baseline was recorded on system %r but this run is %r; the energies "
                "are not comparable" % (saved.get("system"), args.system)
            )
        if (saved.get("sweeps"), saved.get("e_conv")) != (args.sweeps, args.e_conv):
            print(
                "  NOTE: baseline used sweeps=%s e_conv=%s, this run uses %s/%s — part of "
                "any difference is the schedule, not the engine"
                % (saved.get("sweeps"), saved.get("e_conv"), args.sweeps, args.e_conv)
            )
        baseline = saved["strategies"]

    record = {}
    for name in args.strategies.split(","):
        rungs = STRATEGIES[name](case, ladder, args)
        record[name] = rungs
        label = name
        if name == "warm":
            # The seed is capped at each rung's own max_bond, so rungs at or below it get
            # warmup_bond == max_bond and are the `cold` run exactly. Say so, or the
            # identical leading rows read as a bug rather than as the definition.
            same = [M for M in ladder if args.warmup >= M]
            label += "  (warmup_bond = min(%d, M)%s)" % (
                args.warmup,
                "; M = %s therefore identical to cold by construction"
                % ", ".join(map(str, same))
                if same
                else "",
            )
        print_ladder(label, rungs, e_exact)
        if baseline:
            print_diff(name, rungs, baseline)

    if len(record) > 1:
        print("\n  best energy per strategy")
        for name, rungs in record.items():
            best = min(rungs, key=lambda r: r["energy"])
            print(
                "    %-6s %.12f at M=%d (%.0fs total)"
                % (
                    name,
                    best["energy"],
                    best["max_bond"],
                    sum(r["seconds"] for r in rungs),
                )
            )

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(
                {
                    "system": args.system,
                    "ladder": ladder,
                    "sweeps": args.sweeps,
                    "e_conv": args.e_conv,
                    "e_exact": e_exact,
                    "strategies": record,
                },
                fh,
                indent=1,
            )
        print(
            "\nwrote %s — re-run with --baseline %s after changing the engine"
            % (args.json, args.json)
        )


if __name__ == "__main__":
    main()
