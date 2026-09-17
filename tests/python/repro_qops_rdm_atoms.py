#!/usr/bin/env python
"""Regression diagnostic: qops RDMs must describe the state the reported energy belongs to.

FIXED 2026-08-05. This script was the reproducer for a retained-STATE defect (below); it now
exits 0 on every section and is kept as a standalone regression check, wider than the ctest
gates because it also covers both measure_sweep modes, the truncation floor, a max_bond scan
and within-process determinism.

Uses ONLY `_dmrg_qops` directly — no DMRGCI/DMRGSCF, no PySCF interface. PySCF appears
only as an integral source and an exact FCI oracle. This is a DIAGNOSTIC, not a ctest gate:
it exits 0 now that the engine is fixed (2026-08-05) and stays a regression diagnostic.

The defect that was fixed
-------------------------
The sweep energy was exact and `dw == 0`, the 1-RDM traces were exactly the electron counts,
and yet the RDMs did not reconstruct the energy. The engine's own documented invariant
(docs/api.md: "energy reconstruction Sum h.gamma + 1/2 Sum g.Gamma = E is a suite gate")

    E_rec = Sum_pq h[p,q] gamma[p,q] + 1/2 Sum_pqrs g[p,q,r,s] Gamma[p,q,r,s] + ecore  ==  E

was violated by up to ~15 Ha on Li / Be / N -- which turned out to be the EXCITATION ENERGY
to the state the sweep had actually retained. The measurements were faithful all along.

What the script establishes, in order
-------------------------------------
  1. AFFECTED     four atoms at the dmrgscf test_rdm1s.py active spaces. Which ones fail
                  VARIES BETWEEN PROCESSES -- Be and N fail consistently, Li has been seen
                  both broken (2.1 Ha) and clean (6e-15) on the same input. That
                  instability is itself part of the evidence; see section 7.
 1b. BRACKET      BeH2/6-31G CAS(4,4) -- a MOLECULE, and DETERMINISTIC. Scanned over
                  max_bond on ONE set of integrals it is clean at bd <= 12 and broken at
                  bd >= 16, the exact ceiling 4**(ncas/2). That isolates the trigger to
                  "the retained basis reaches the full dimension of the space", i.e. rho
                  acquires zero (degenerate) eigenvalues whose eigenvector basis is
                  arbitrary. This is the case to debug against: it needs no atom, no
                  degenerate p shell, and it does not move between runs.
  2. CONTROLS     every configuration the shipped code actually uses -- restricted AND the
                  5-block unrestricted path -- is clean. So this is not "the RDM path is
                  broken", and the committed tests/example/validation are not affected.
  3. TRUNCATION   a truncated MPS legitimately shows a dw-LEVEL residual: on H6 the
                  residual tracks dw over five orders of magnitude (ratio 2-4x) and
                  collapses to 1e-14 the moment dw hits 0. That is NOT this defect, and it
                  is why the invariant must be tested dw-aware rather than against a flat
                  tolerance. The defect's signature is dw == 0 with a Ha-SCALE error --
                  13+ orders of magnitude above the truncation floor.
  4. S2 ROUTES    the sweep-pass value, `measure_s2(ab_ovlp=I)` and PySCF's own
                  `spin_square_general` fed OUR RDMs agree to ~1e-15: the <S^2> code is
                  fine, it is faithfully reporting a bad RDM. Note Li has the CORRECT
                  <S^2> while its RDMs are wrong -- <S^2> is not a reliable canary, only
                  the energy-reconstruction invariant catches every case.
  5. MEASURE      `measure_sweep=1` (default) and `measure_sweep=0` (legacy post-hoc walk)
                  are BOTH wrong, with different wrong values, and mode 0 additionally
                  breaks particle-number conservation: whatever is wrong sits upstream of
                  both measurement strategies.
  6. BOND SCAN    not truncation, and not a threshold: erratic and NON-MONOTONIC in
                  max_bond, with dw == 0 and the energy exact to ~1e-13 throughout. Which
                  bonds are clean changes between processes.
  7. DETERMINISM  repeated runs on identical integrals in one process are bit-identical, so
                  bit-determinism is intact and the wrongness is systematic per input, not
                  noise. (Across processes the answer moves, tracking the ~1e-8 variation
                  in PySCF's ROHF mo_coeff.)

ROOT CAUSE (fixed in 2c81126, with the edge-bond fix in e968017). Not the measurement path
and not the decimation: a RETAINED-STATE defect in the sweep.

  1. A fully lossless warm-up returned the empty "lossless marker" BlockC, which makes
     predict_forward/backward bail out -- so a fully lossless run had NO White transport in
     its first sweep and every bond solved from a COLD START. Lossless steps now build the
     real sector-pure block-H eigenbasis isometry.
  2. The cold start seeded Davidson with a fixed-pattern xorshift vector, which on Li
     CAS(5,3) CONVERGED (residual < rtol) onto an excited eigenstate -- FCI root 4 -- that
     every later sweep then reproduced self-consistently. Cold starts now seed the
     lowest-DIAGONAL basis state plus a small random admixture.

Everything the sections below measured follows from that: the affected cases were exactly the
ones whose warm-up was fully lossless (hence degenerate/lossless-ceiling correlates such as
the section 1b bracket), the reported best-bond energy still belonged to the ground state, and
a 1e-8 perturbation of the orbitals flipped which eigenstate the cold start converged onto.

Run
---
    OMP_NUM_THREADS=4 PYTHONPATH=<repo>/build python -u tests/python/repro_qops_rdm_atoms.py

Exit 0 = every case satisfies the invariant (expected today). Exit 1 = the defect has
REGRESSED. Exit 2 = a control regressed, which would be new and worse.
"""

from __future__ import annotations

import os
import sys

import numpy as np

try:
    import _dmrg_qops as q
except ImportError:
    sys.exit(
        "_dmrg_qops not importable — build it and set PYTHONPATH=<repo>/build\n"
        "  cmake --build build --target _dmrg_qops -j8"
    )

from pyscf import ao2mo, fci, gto, mcscf, scf
from pyscf.fci import spin_op

# The invariant holds at ~1e-14 for an untruncated state, but a truncated MPS is only
# self-consistent to O(dw) (measured on H6: residual = 2-4x dw over five decades). So the
# test has to be dw-aware, or any run with real truncation would look like a defect.
ATOL, DW_FACTOR = 1e-9, 50.0
affected, regressions = [], []


def violates(r):
    """True if E_rec != E by more than truncation can explain."""
    return abs(r["e_rec"] - r["e"]) > max(ATOL, DW_FACTOR * r["dw"])


# ------------------------------------------------------------------ integral setup


def restricted_cas(mol, ncas, nelec):
    """(h1e, g2e_dense, ecore, nelecas) for a CAS, in the engine's conventions.

    `get_h2eff()` on the restricted path returns a 4-fold-packed (npair, npair) array, so
    `ao2mo.restore(1, ...)` is required. All arrays forced C-contiguous fp64, which is what
    the nanobind signatures take.
    """
    mf = scf.ROHF(mol) if mol.spin else scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.run()
    mc = mcscf.CASCI(mf, ncas, nelec)
    mc.verbose = 0
    h1e, ecore = mc.get_h1eff()
    g2e = ao2mo.restore(1, mc.get_h2eff(), ncas)
    return (
        np.ascontiguousarray(h1e, dtype=float),
        np.ascontiguousarray(g2e, dtype=float),
        float(ecore),
        tuple(int(x) for x in mc.nelecas),
    )


def unrestricted_cas(mol, ncas, nelecas):
    """The 5-block UHF path: (ha, hb, gaa, gab, gbb, ecore, nelecas) + the a/b MO overlap.

    `ucasci.get_h2eff()` returns blocks that are ALREADY dense norb**4 (it does its own
    `restore(1)`), so no unpacking here — applying it would change the Hamiltonian.
    """
    umf = scf.UHF(mol).run()
    mc = mcscf.UCASCI(umf, ncas, nelecas)
    mc.verbose = 0
    (ha, hb), ecore = mc.get_h1eff()
    gaa, gab, gbb = mc.get_h2eff()

    def c(x):
        return np.ascontiguousarray(x, dtype=float)

    nc, S = mc.ncore, umf.get_ovlp()
    Ca = mc.mo_coeff[0][:, nc[0] : nc[0] + ncas]
    Cb = mc.mo_coeff[1][:, nc[1] : nc[1] + ncas]
    return (c(ha), c(hb), c(gaa), c(gab), c(gbb), float(ecore), tuple(int(x) for x in mc.nelecas), c(Ca.T @ S @ Cb))


def fci_reference(h1e, g2e, ncas, nelecas, ecore):
    e, civec = fci.direct_spin1.kernel(h1e, g2e, ncas, nelecas, ecore=ecore)
    (dm1a, dm1b), _ = fci.direct_spin1.make_rdm12s(civec, ncas, nelecas)
    ss = spin_op.spin_square(civec, ncas, nelecas)[0]
    return e, dm1a, dm1b, ss


# ---------------------------------------------------------------------- the probes


def run_restricted(h1e, g2e, ecore, nelecas, max_bond, n_sweeps=8, tuning=None):
    ncas = h1e.shape[0]
    eye = np.eye(ncas)
    drv = q.Dmrg(h1e, g2e, ecore, sum(nelecas), nelecas[0] - nelecas[1], gpu=True, tuning=tuning or {})
    try:
        e, dw = drv.compute(max_bond, n_sweeps)
        dm1a, dm1b = drv.make_rdm1()
        dm2aa, dm2ab, dm2bb = drv.make_rdm2()
        dm2 = dm2aa + dm2bb + dm2ab + dm2ab.transpose(2, 3, 0, 1)  # dm2ba = dm2ab^T
        e_rec = np.einsum("pq,pq->", h1e, dm1a + dm1b) + 0.5 * np.einsum("pqrs,pqrs->", g2e, dm2) + ecore
        return {
            "e": e,
            "dw": dw,
            "e_rec": e_rec,
            "tr_a": dm1a.trace(),
            "tr_b": dm1b.trace(),
            "dm1a": dm1a,
            "dm1b": dm1b,
            "s2_sweep": drv.measure_s2(),
            "s2_rdm": drv.measure_s2(ab_ovlp=eye),
            "s2_pyscf": spin_op.spin_square_general(dm1a, dm1b, dm2aa, dm2ab, dm2bb, (eye, eye), eye)[0],
        }
    finally:
        drv.cleanup()


def run_unrestricted(ha, hb, gaa, gab, gbb, ecore, nelecas, W, max_bond, n_sweeps=8):
    """Same invariant on the spin-resolved energy expression.

    E = sum h_a.g_a + sum h_b.g_b + 1/2 sum g_aa.G_aa + 1/2 sum g_bb.G_bb + sum g_ab.G_ab
    The ab block carries coefficient 1, not 1/2: G_ba is its transpose, so 2 x 1/2.
    """
    drv = q.Dmrg(ha, hb, gaa, gab, gbb, ecore, sum(nelecas), nelecas[0] - nelecas[1], gpu=True)
    try:
        e, dw = drv.compute(max_bond, n_sweeps)
        dm1a, dm1b = drv.make_rdm1()
        dm2aa, dm2ab, dm2bb = drv.make_rdm2()
        e_rec = (
            np.einsum("pq,pq->", ha, dm1a)
            + np.einsum("pq,pq->", hb, dm1b)
            + 0.5 * np.einsum("pqrs,pqrs->", gaa, dm2aa)
            + 0.5 * np.einsum("pqrs,pqrs->", gbb, dm2bb)
            + np.einsum("pqrs,pqrs->", gab, dm2ab)
            + ecore
        )
        return {
            "e": e,
            "dw": dw,
            "e_rec": e_rec,
            "tr_a": dm1a.trace(),
            "tr_b": dm1b.trace(),
            "dm1a": dm1a,
            "dm1b": dm1b,
            "s2_sweep": drv.measure_s2(ab_ovlp=W),
            "s2_rdm": drv.measure_s2(ab_ovlp=W),
            "s2_pyscf": spin_op.spin_square_general(
                dm1a, dm1b, dm2aa, dm2ab, dm2bb, (np.eye(ha.shape[0]),) * 2, np.eye(ha.shape[0])
            )[0],
        }
    finally:
        drv.cleanup()


def report(tag, r, e_fci, want_a, want_b, ss_exact, expect_clean, note=""):
    """Print one probe. `expect_clean=True` means a violation here is a REGRESSION."""
    bad = violates(r)
    if bad:
        (regressions if expect_clean else affected).append(tag)
    verdict = "ok" if not bad else ("<== REGRESSION" if expect_clean else "<== INVARIANT VIOLATED")
    dfci = "" if e_fci is None else "  dE(FCI) %8.2e" % abs(r["e"] - e_fci)
    print("  %-32s E %17.12f%s  dw %7.1e" % (tag, r["e"], dfci, r["dw"]))
    print(
        "  %-32s dE(E_rec vs E) %8.2e   traces %.8f/%.8f (want %g/%g)   %s"
        % ("", abs(r["e_rec"] - r["e"]), r["tr_a"], r["tr_b"], want_a, want_b, verdict)
    )
    if ss_exact is not None:
        print(
            "  %-32s <S^2> %.6f (exact %.2f)%s"
            % ("", r["s2_sweep"], ss_exact, "" if abs(r["s2_sweep"] - ss_exact) < 1e-6 else "   <- also wrong")
        )
    if note:
        print("  %-32s %s" % ("", note))
    return bad


def banner(text):
    print("\n" + text + "\n" + "-" * len(text) + "\n")


print(__doc__.split("Run\n---")[0].rstrip())
print("=" * 98)
print(
    "_dmrg_qops %s   CUDA_VISIBLE_DEVICES=%s   OMP_NUM_THREADS=%s"
    % (q.version(), os.environ.get("CUDA_VISIBLE_DEVICES", "all"), os.environ.get("OMP_NUM_THREADS", "unset"))
)
print("=" * 98)

# ================================================================ 1. affected cases
banner("[1] AFFECTED — atoms, def2-SVP, the pyscf/dmrgscf test_rdm1s.py active spaces")
ATOMS = [("Li", 1, 5, 3, 0.75), ("Be", 0, 6, 4, 0.00), ("N", 3, 9, 7, 3.75), ("F", 1, 4, 7, 0.75)]
store = {}
for atom, spin, ncas, nelec, ss_exact in ATOMS:
    mol = gto.Mole(atom="%s 0 0 0" % atom, basis="def2-SVP", spin=spin, verbose=0).build()
    h1e, g2e, ecore, nelecas = restricted_cas(mol, ncas, nelec)
    e_fci, fa, fb, ss_f = fci_reference(h1e, g2e, ncas, nelecas, ecore)
    store[atom] = (h1e, g2e, ecore, nelecas, e_fci, fa, fb)
    r = run_restricted(h1e, g2e, ecore, nelecas, 500)
    report(
        "%s CAS(%d,%d) 2Sz=%d bd=500" % (atom, ncas, nelec, spin),
        r,
        e_fci,
        nelecas[0],
        nelecas[1],
        ss_f,
        expect_clean=False,
        note="max|dm1a-fci| %.2e   max|dm1b-fci| %.2e" % (abs(r["dm1a"] - fa).max(), abs(r["dm1b"] - fb).max()),
    )

# ================================================================= 1b. the bracket
banner("[1b] BRACKET — BeH2/6-31G CAS(4,4): the trigger, isolated to one bond dimension")

# The most informative case in this script, and the one to debug against: a MOLECULE, and
# DETERMINISTIC (six raw runs on these same integrals give the same sha1(dm1a)). Integrals are
# built ONCE and reused, so the only thing varying below is max_bond. The exact ceiling is
# 4**(4//2) = 16, and that is precisely where the defect switches on:
#
#   bd <= 12  ->  no more states kept than rho has support for  ->  CLEAN
#   bd >= 16  ->  the null space is retained too                 ->  BROKEN
#
# so the trigger is retaining rho eigenvectors with zero (hence degenerate) eigenvalues, whose
# basis within that block is arbitrary. The energy is invariant under a rotation there; the
# measurement is not. (bd=12 being clean at dw == 0 puts this state's Schmidt rank at 12-15:
# just enough that 12 kept states are all supported and 16 are not.) A fix must make the two
# halves of this table agree.
beh2 = gto.M(atom="Be 0 0 0; H 0 0 1.3; H 0 0 -1.3", basis="6-31G", verbose=0)
beh2_ints = restricted_cas(beh2, 4, 4)
e_fci_beh2, fa_b, fb_b, ss_beh2 = fci_reference(*beh2_ints[:2], 4, beh2_ints[3], beh2_ints[2])
for bd in (4, 8, 12, 16, 24, 64):
    exact_dim = bd >= 4 ** (4 // 2)
    r = run_restricted(*beh2_ints[:3], beh2_ints[3], bd)
    report(
        "BeH2 CAS(4,4) bd=%-3d %s" % (bd, "ceiling+" if exact_dim else "below"),
        r,
        e_fci_beh2,
        2,
        2,
        ss_beh2,
        expect_clean=not exact_dim,
        note="max|dm1a-fci| %.2e" % abs(r["dm1a"] - fa_b).max(),
    )
print("  Same integrals, same state, energy exact to ~2e-15 in every row. The residual and")
print("  <S^2> flip together at bd = 16 and stay flipped — bit-identically — for every larger")
print("  bond dimension. Nothing about the physics changes across this table.")

# ============================================== 2. controls: the shipped configurations
banner("[2] CONTROLS — every configuration the shipped code uses; all must be CLEAN")

h6 = gto.M(atom=";".join("H 0 0 %f" % (0.9 * i) for i in range(6)), basis="sto-3g", verbose=0)
h6_ints = restricted_cas(h6, 6, 6)
e_fci6, fa6, fb6, ss6 = fci_reference(*h6_ints[:2], 6, h6_ints[3], h6_ints[2])
for bd in (64, 200, 500):
    r = run_restricted(*h6_ints[:3], h6_ints[3], bd)
    report(
        "H6/sto-3g CAS(6,6) bd=%d" % bd,
        r,
        e_fci6,
        3,
        3,
        ss6,
        expect_clean=True,
        note="gpu_dmrg_scf.py demo + VALIDATION.md" if bd == 200 else "",
    )

b = 1.4
n2 = gto.M(verbose=0, atom=[["N", (0, 0, -b / 2)], ["N", (0, 0, b / 2)]], basis="ccpvdz")
n2_ints = restricted_cas(n2, 4, 4)
e_fciN2 = fci_reference(*n2_ints[:2], 4, n2_ints[3], n2_ints[2])[0]
r = run_restricted(*n2_ints[:3], n2_ints[3], 1000)
report(
    "N2/ccpvdz CAS(4,4) bd=1000",
    r,
    e_fciN2,
    2,
    2,
    0.0,
    expect_clean=True,
    note="tests/python/test_dmrgci_n2.py (dmrgscf reference -108.913786407955)",
)

h8 = gto.M(verbose=0, atom=[["H", (0, 0, i - 3.5)] for i in range(8)], basis="sto-3g", symmetry=True)
h8_ints = restricted_cas(h8, 4, 4)
e_fciH8 = fci_reference(*h8_ints[:2], 4, h8_ints[3], h8_ints[2])[0]
r = run_restricted(*h8_ints[:3], h8_ints[3], 1000)
report("H8/sto-3g CAS(4,4) bd=1000", r, e_fciH8, 2, 2, 0.0, expect_clean=True, note="examples/python/dmrgscf_h8.py")

print()
print("  --- the UNRESTRICTED path (5 integral blocks, spin-resolved energy expression) ---")
o2 = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="sto-3g", spin=2, verbose=0)
r = run_unrestricted(*unrestricted_cas(o2, 6, (5, 3)), 200)
report(
    "O2 triplet UHF CAS(6,6) bd=200",
    r,
    None,
    5,
    3,
    None,
    expect_clean=True,
    note="VALIDATION.md unrestricted case; <S^2> %.10f (physical, UHF orbitals)" % r["s2_sweep"],
)
n2u = gto.M(atom="N 0 0 0; N 0 0 1.10", basis="sto-3g", spin=0, verbose=0)
r = run_unrestricted(*unrestricted_cas(n2u, 6, (3, 3)), 200)
report(
    "N2 closed-shell UHF CAS(6,6) bd=200",
    r,
    None,
    3,
    3,
    None,
    expect_clean=True,
    note="UHF constructor fed a closed shell; <S^2> %.2e" % r["s2_sweep"],
)

# ================================================== 3. truncation is NOT this defect
banner("[3] TRUNCATION — a truncated MPS is self-consistent only to O(dw); not the defect")
print("  %-5s %-11s %-11s %-11s %-14s" % ("bd", "dw", "dE(FCI)", "dE(E_rec)", "residual/dw"))
for bd in (8, 12, 16, 24, 32, 48, 64):
    r = run_restricted(*h6_ints[:3], h6_ints[3], bd)
    res = abs(r["e_rec"] - r["e"])
    print(
        "  %-5d %-11.2e %-11.2e %-11.2e %-14s%s"
        % (
            bd,
            r["dw"],
            abs(r["e"] - e_fci6),
            res,
            ("%.2f" % (res / r["dw"])) if r["dw"] > 0 else "n/a (dw=0)",
            "   <== REGRESSION" if violates(r) else "",
        )
    )
    if violates(r):
        regressions.append("H6 bd=%d (truncation scan)" % bd)
print("\n  The residual tracks dw (ratio ~2-4x) and collapses to ~1e-14 at dw == 0.")
print("  Contrast section 1: dw == 0 with a Ha-scale residual, 13+ decades above this floor.")

# ============================================================== 4. the three S2 routes
banner("[4] <S^2> ROUTES on N — all three agree, so the S^2 code is not at fault")
h1e, g2e, ecore, nelecas, e_fciN, faN, fbN = store["N"]
r = run_restricted(h1e, g2e, ecore, nelecas, 500)
print("  sweep-pass measure_s2()            = %.10f" % r["s2_sweep"])
print("  measure_s2(ab_ovlp=I)              = %.10f" % r["s2_rdm"])
print("  pyscf spin_square_general(our RDM) = %.10f   <- independent implementation" % r["s2_pyscf"])
print("  exact (FCI)                        = 3.7500000000")
print(
    "  spread between the three routes    = %.2e  (they agree; all wrong together)"
    % max(abs(r["s2_sweep"] - r["s2_rdm"]), abs(r["s2_sweep"] - r["s2_pyscf"]))
)
print("\n  NOTE section 1: Li has the CORRECT <S^2> (0.75) while its RDMs are off by ~1.0.")
print("  <S^2> is not a reliable canary -- only the E_rec invariant catches every case.")

# ========================================================= 5. both measurement modes
banner("[5] MEASUREMENT MODE on N — measure_sweep 1 (default) vs 0 (legacy walk)")
for ms in (1, 0):
    r = run_restricted(h1e, g2e, ecore, nelecas, 500, tuning={"measure_sweep": ms})
    report(
        "N measure_sweep=%d" % ms,
        r,
        e_fciN,
        5,
        2,
        3.75,
        expect_clean=False,
        note="mode 0 also breaks particle number" if ms == 0 else "",
    )

# ==================================================================== 6. the bond scan
banner("[6] BOND SCAN on N — non-monotonic; dw == 0 and E exact where it still fails")
for bd in (128, 256, 300, 400, 500):
    r = run_restricted(h1e, g2e, ecore, nelecas, bd)
    report("N bd=%d" % bd, r, e_fciN, 5, 2, None, expect_clean=False)

# ===================================================================== 7. determinism
banner("[7] DETERMINISM — same integrals, same process, twice: must be bit-identical")
a = run_restricted(h1e, g2e, ecore, nelecas, 500)
c = run_restricted(h1e, g2e, ecore, nelecas, 500)
same = a["e"] == c["e"] and np.array_equal(a["dm1a"], c["dm1a"]) and a["s2_sweep"] == c["s2_sweep"]
print(
    "  dE = %r   max|d dm1a| = %r   d<S^2> = %r"
    % (c["e"] - a["e"], abs(c["dm1a"] - a["dm1a"]).max(), c["s2_sweep"] - a["s2_sweep"])
)
print(
    "  -> %s"
    % (
        "BIT-IDENTICAL (deterministic; the wrongness is systematic, not noise)"
        if same
        else "DIFFERS (non-deterministic — that would be a NEW defect)"
    )
)
if not same:
    regressions.append("determinism")

# ============================================================================ verdict
print("\n" + "=" * 98)
if regressions:
    print("CONTROL REGRESSED — a configuration that must be clean is not:")
    for f in regressions:
        print("    %s" % f)
    print(
        "\nThis is new and worse than the known defect. The shipped tests/example/"
        "validation\nrely on these configurations."
    )
    sys.exit(2)
if affected:
    print("DEFECT REPRODUCED — invariant violated in %d case(s):" % len(affected))
    for f in affected:
        print("    %s" % f)
    print(
        "\nAll controls clean. Energies exact and dw == 0 throughout, so this is the\n"
        "measurement/renormalization path, not the sweep."
    )
    sys.exit(1)
print("All cases satisfy Sum h.gamma + 1/2 Sum g.Gamma + ecore == E — the defect is FIXED.")
sys.exit(0)
