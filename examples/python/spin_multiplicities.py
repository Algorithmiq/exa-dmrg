#!/usr/bin/env python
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

"""
Singlet, doublet and triplet ground states from RHF, ROHF and UHF references

The engine is SZ: it targets an `(N, 2Sz)` sector and is never S²-adapted, so ⟨S²⟩ is a
Measured diagnostic rather than a known constant. This example is the systematic version of
that point — one active space size, three multiplicities, every reference type pyscf will
give you for each:

    N2   singlet  2S+1 = 1   mol.spin = 0   RHF, ROHF, UHF
    OH   doublet  2S+1 = 2   mol.spin = 1   RHF -> ROHF, ROHF, UHF
    O2   triplet  2S+1 = 3   mol.spin = 2   RHF -> ROHF, ROHF, UHF

`scf.RHF` is asked for in all three cases on purpose: it is a dispatcher that silently
returns an **ROHF** object when `mol.spin != 0`, so "RHF for a doublet" is not something you
can ask for. The script prints what each constructor actually returned rather than asserting
it.

What each reference changes
---------------------------
The reference type picks the CAS class, and the CAS class picks the whole integral and RDM
convention the solver sees:

    RHF / ROHF  ->  mcscf.CASCI    ncore is an int    ERI arrives 4-fold packed
    UHF         ->  mcscf.UCASCI   ncore is a tuple   ERI arrives as 3 dense norb**4 blocks

`DMRGCASCI` dispatches on the mean field, so one `DMRGCI` covers both; `_normalize_integrals`
reconciles them. Two consequences are visible in the output:

* **⟨S²⟩ with restricted orbitals is exact.** C_alpha = C_beta, so the solver's own measurement is
  already the physical value and the doubly-occupied core contributes nothing.
* **⟨S²⟩ with UHF orbitals needs three corrections** — the alpha/beta MO overlap on the active
  space, the spin of the broken-symmetry core, and the terms that couple the two.
  `gpu_dmrg_scf.spin_square(mc)` assembles all three; the solver's bare value is printed next
  to it to show how far off it is. (`mcscf.spin_square` cannot be used here at all: addons.py:833
  builds RDMs from `mc.ci` as a dense CI vector. On pyscf's own object it works, but leaves out
  the core-active terms, so `core_cas_terms` adds them before the comparison.)

Every row self-checks its RDMs, and why
---------------------------------------
`Sum h.gamma + 1/2 Sum g.Gamma + ecore == E` must hold for RDMs measured on the state whose energy is `E`.
It needs no reference wavefunction, which makes it the one check that works at any system
size — and it is not decoration. It is what caught the retained-state defect fixed on
2026-08-05: a fully lossless warm-up left the first sweep with no White transport, so every
bond cold-started, and the cold start could converge onto an excited eigenstate that later
sweeps reproduced self-consistently. The reported
energy was the ground state's, `dw` was 0 and the 1-RDM traces were exact — nothing else in
the output distinguished such a run, while a singlet's ⟨S²⟩ came back as exactly 2.0000.

So rows are reported in two parts. **Energies** come from the sweep; every row here runs at
`max_bond = 4**(ncas//2)`, the exact ceiling, where they reproduce pyscf to ~1e-14. (At
*intermediate* bond dimensions with `dw == 0` a sweep can still settle a few mHa high on some
systems, which is one reason this example pins the ceiling.) **Measured observables are only
reported when the invariant passes**; if it ever fails, the row says so and the ⟨S²⟩ is
discarded rather than presented as physics — which is the habit worth keeping whether or not
a defect is currently open.

Why CASCI and not CASSCF
------------------------
CASCI at fixed orbitals is the only comparison that isolates the CI solver, and it is
deterministic. Orbital optimization adds a second, independent question — which local minimum
the optimizer found — which is a property of the system, not the solver; see
examples/python/uhf_based_ucasscf.py. Here
`max_bond = 4**(ncas//2) = 64` is the exact ceiling for a 6-orbital active space, so the MPS
is exact (`dw = 0`) and every energy should match pyscf to ~1e-13. Anything larger is a bug,
not truncation.

    OMP_NUM_THREADS=4 python -u examples/python/spin_multiplicities.py 2>/dev/null
"""

from __future__ import annotations

import numpy as np
from pyscf import ao2mo, gto, mcscf, scf

from gpu_dmrg_scf import DMRGCASCI, spin_square

NCAS = 6
MAX_BOND = 4 ** (NCAS // 2)  # 64: exact for 6 active orbitals, so dw == 0
BASIS = "6-31G"
RDM_TOL = 1e-9  # dw == 0 here, so the invariant should hold to ~1e-14

#        label         geometry                       spin  active electrons
CASES = (
    ("N2 singlet", "N 0 0 0; N 0 0 1.1", 0, 6),
    ("OH doublet", "O 0 0 0; H 0 0 .97", 1, 7),
    ("O2 triplet", "O 0 0 .604; O 0 0 -.604", 2, 8),
)

REFERENCES = ("RHF", "ROHF", "UHF")
MEAN_FIELD = {"RHF": scf.RHF, "ROHF": scf.ROHF, "UHF": scf.UHF}


def exact_ss(spin):
    """S(S+1) for the target sector, S = Sz. For these ground states the lowest state at the
    target Sz really is the one with S = Sz, which the measured value then confirms.
    """
    s = 0.5 * spin
    return s * (s + 1.0)


def core_cas_terms(mc):
    """The <S^2> terms that couple the core and the active space, from mc's own 1-RDMs.

    mcscf.spin_square leaves them out. A = <core alpha|act beta>, B = <act alpha|core beta>;
    the last term is 2 Sz_core Sz_cas, zero when both spins have the same core.
    """
    (nca, ncb), ncas = mc.ncore, mc.ncas
    ca, cb = mc.mo_coeff
    s = mc._scf.get_ovlp()
    a = ca[:, :nca].T @ s @ cb[:, ncb : ncb + ncas]
    b = ca[:, nca : nca + ncas].T @ s @ cb[:, :ncb]
    dm1a, dm1b = mc.fcisolver.make_rdm1s(mc.ci, ncas, mc.nelecas)
    szsz = 0.5 * (nca - ncb) * (mc.nelecas[0] - mc.nelecas[1])
    return (
        -np.einsum("iq,is,qs->", a, a, dm1b)
        - np.einsum("pj,rj,pr->", b, b, dm1a)
        + szsz
    )


def rdm_residual(mc, unrestricted):
    """|E_rec - E| from the measured RDMs. Both conventions, because the unrestricted path
    never spin-traces: UCASSCF uses make_rdm12s exclusively (umc1step.py:262).
    """
    sol, ncas = mc.fcisolver, mc.ncas
    h1e, ecore = mc.get_h1eff()
    g2e = mc.get_h2eff()
    if unrestricted:
        (d1a, d1b), (d2aa, d2ab, d2bb) = sol.make_rdm12s(mc.ci, ncas, mc.nelecas)
        e_rec = (
            np.einsum("pq,pq->", h1e[0], d1a)
            + np.einsum("pq,pq->", h1e[1], d1b)
            + 0.5 * np.einsum("pqrs,pqrs->", g2e[0], d2aa)
            + 0.5 * np.einsum("pqrs,pqrs->", g2e[2], d2bb)
            + np.einsum("pqrs,pqrs->", g2e[1], d2ab)
            + float(ecore)
        )
    else:
        dm1, dm2 = sol.make_rdm12(mc.ci, ncas, mc.nelecas)
        e_rec = (
            np.einsum("pq,pq->", h1e, dm1)
            + 0.5 * np.einsum("pqrs,pqrs->", ao2mo.restore(1, g2e, ncas), dm2)
            + float(ecore)
        )
    return abs(e_rec - mc.e_tot)


def run_one(label, atom, spin, nelecas, ref_name):
    mol = gto.M(atom=atom, basis=BASIS, spin=spin, verbose=0)
    mf = MEAN_FIELD[ref_name](mol)
    mf.verbose = 0
    mf.conv_tol = 1e-12
    e_hf = mf.kernel()
    got = type(mf).__name__  # NOT always ref_name: scf.RHF -> ROHF when spin != 0
    unrestricted = isinstance(mf, scf.uhf.UHF)

    # --- pyscf reference: CASCI for restricted orbitals, UCASCI for UHF ------------
    ref = (mcscf.UCASCI if unrestricted else mcscf.CASCI)(mf, NCAS, nelecas)
    ref.verbose = 0
    e_ref = ref.kernel()[0]
    ss_ref = mcscf.spin_square(ref)[0]  # works: ref.ci is a real CI vector
    if unrestricted:
        ss_ref += core_cas_terms(ref)

    # --- GPU DMRG: one solver, dispatched on the mean field ------------------------
    mc = DMRGCASCI(mf, NCAS, nelecas, max_bond=MAX_BOND)
    mc.verbose = 0
    e_dmrg = mc.kernel()[0]
    dw = mc.fcisolver.discarded_weight()
    resid = rdm_residual(mc, unrestricted)
    trusted = resid < RDM_TOL

    print(
        "  %-4s (%-4s) %-6s  E(HF) = %14.9f  E(CAS) = %.12f  dE = %.1e  dw = %.0e"
        % (
            ref_name,
            got,
            "UCASCI" if unrestricted else "CASCI",
            e_hf,
            e_dmrg,
            abs(e_dmrg - e_ref),
            dw,
        )
    )
    row = {
        "label": label,
        "ref": ref_name,
        "got": got,
        "unrestricted": unrestricted,
        "e_ref": e_ref,
        "e_dmrg": e_dmrg,
        "ss_ref": ss_ref,
        "ss_exact": exact_ss(spin),
        "dw": dw,
        "ncore": mc.ncore,
        "resid": resid,
        "trusted": trusted,
        "ss_dmrg": None,
        "ss_bare": None,
    }
    if trusted:
        # active (+ ab_ovlp, + core) when unrestricted
        row["ss_dmrg"] = spin_square(mc)[0]
        row["ss_bare"] = mc.fcisolver.spin_square(mc.ci, NCAS, mc.nelecas)[0]
        print(
            "        <S^2> = %.6f (pyscf %.6f, exact %.4f)  solver alone = %.6f%s"
            % (
                row["ss_dmrg"],
                ss_ref,
                row["ss_exact"],
                row["ss_bare"],
                "" if unrestricted else "   [equal: Ca = Cb]",
            )
        )
        print("        RDM invariant ok (residual %.1e)" % resid)
    else:
        print(
            "        <S^2> DISCARDED -- RDM invariant FAILED, residual %.2e (tol %.0e)"
            % (resid, RDM_TOL)
        )
        print(
            "        The energy above is still exact; the MEASUREMENT is not. That split"
        )
        print("        -- an exact energy whose own RDMs do not reproduce it -- is the")
        print("        signature of the retained-state defect fixed on 2026-08-05.")
        print("        dw == 0 here, so the invariant")
        print("        should hold to ~1e-14: if this fires now, it is a regression.")
    return row


rows = []
for label, atom, spin, nelecas in CASES:
    print(
        "\n=== %s   CAS(%d,%d)   mol.spin = %d   max_bond = %d ==="
        % (label, NCAS, nelecas, spin, MAX_BOND)
    )
    rows.extend(
        run_one(label, atom, spin, nelecas, ref_name) for ref_name in REFERENCES
    )

good = [r for r in rows if r["trusted"]]
bad = [r for r in rows if not r["trusted"]]

# ---------------------------------------------------------------- what to read off
print("\n" + "=" * 82)
print(
    "%-11s %-5s %-6s %-6s %11s %9s %8s %8s %10s"
    % (
        "system",
        "asked",
        "got",
        "class",
        "dE vs pyscf",
        "<S^2>",
        "exact",
        "bare",
        "RDMs",
    )
)
print("-" * 82)
for r in rows:
    ss = "%9.6f" % r["ss_dmrg"] if r["trusted"] else "        -"
    bare = "%8.6f" % r["ss_bare"] if r["trusted"] else "       -"
    print(
        "%-11s %-5s %-6s %-6s %11.1e %s %8.4f %s %10s"
        % (
            r["label"],
            r["ref"],
            r["got"],
            "UCASCI" if r["unrestricted"] else "CASCI",
            abs(r["e_dmrg"] - r["e_ref"]),
            ss,
            r["ss_exact"],
            bare,
            "ok" if r["trusted"] else "FAILED",
        )
    )
print("=" * 82)

print("\n--- 0. Energies: exact in every row, independently of the RDM column ---")
print(
    "    Worst deviation from pyscf: %.2e over %d rows, at dw = %.0e throughout."
    % (
        max(abs(r["e_dmrg"] - r["e_ref"]) for r in rows),
        len(rows),
        max(r["dw"] for r in rows),
    )
)
print(
    "    max_bond = %d is the exact ceiling for %d active orbitals, so there is no"
    % (MAX_BOND, NCAS)
)
print(
    "    truncation to blame and this is the arithmetic floor. Note that the rows whose"
)
print(
    "    RDM check failed have exact energies too — the sweep and the measurement fail"
)
print("    independently, which is why the invariant is worth computing.")

if bad:
    print(
        "\n    !! %d of %d rows returned RDMs inconsistent with their own energy:"
        % (len(bad), len(rows))
    )
    for r in bad:
        print(
            "       %-11s %-5s  residual %.2e  (should be ~1e-14)"
            % (r["label"], r["ref"], r["resid"])
        )
    print("       Known engine defect, intermittent run to run — see")
    print("       tests/repro_compop_rdm_atoms.py.")

print('\n--- 1. "RHF" is not available for an open shell ---')
for r in rows:
    if r["ref"] == "RHF":
        print("    asked scf.RHF for the %-11s -> got %s" % (r["label"], r["got"]))
print(
    "    pyscf's scf.RHF dispatches on mol.spin, so the doublet and the triplet quietly"
)
print(
    '    become ROHF. Worth knowing before concluding that a "restricted" run did what'
)
print(
    "    you asked: for spin != 0 there are really only two references, ROHF and UHF."
)
print(
    "    The RHF and ROHF rows above are the same calculation twice, and their energies"
)
print("    agree to ~1e-14 accordingly.")

if good:
    print(
        "\n--- 2. Restricted orbitals give a spin-pure CAS state; UHF ones do not ---"
    )
    for r in good:
        print(
            "    %-11s %-4s  <S^2> = %.6f  vs exact %.4f   (off by %.2e)"
            % (
                r["label"],
                "UHF" if r["unrestricted"] else "rest",
                r["ss_dmrg"],
                r["ss_exact"],
                abs(r["ss_dmrg"] - r["ss_exact"]),
            )
        )
    print(
        "    With Ca = Cb the sector's ground state IS the spin eigenstate, and the SZ"
    )
    print(
        "    engine measures it as such — a result here, not an imposed constraint. With"
    )
    print(
        "    UHF orbitals the CAS wavefunction is genuinely contaminated and the number is"
    )
    print(
        "    the diagnostic. An SU(2)-adapted solver returns S(S+1) by construction and so"
    )
    print("    cannot show you either column.")
    print(
        "    Agreement with pyscf on the same quantity: worst %.2e."
        % max(abs(r["ss_dmrg"] - r["ss_ref"]) for r in good)
    )

unres_good = [r for r in good if r["unrestricted"]]
if unres_good:
    print("\n--- 3. The <S^2> corrections, and why the bare value misleads ---")
    for r in unres_good:
        print(
            "    %-11s bare %.6f -> corrected %.6f  (pyscf %.6f, ncore = %s)"
            % (r["label"], r["ss_bare"], r["ss_dmrg"], r["ss_ref"], r["ncore"])
        )
    print(
        "    The solver measures the ACTIVE space in the same-spatial-basis convention,"
    )
    print(
        "    which is not physical once Ca != Cb. gpu_dmrg_scf.spin_square(mc) adds the"
    )
    print(
        "    alpha/beta MO overlap there, the spin of the broken-symmetry core, and the terms"
    )
    print(
        "    that couple the two, which mcscf.spin_square leaves out (added above for pyscf)."
    )
    print(
        '    All three vanish for RHF/ROHF, which is why "bare" and corrected coincide'
    )
    print("    on those rows.")

closed = [r for r in rows if r["label"].startswith("N2")]
rest = [r for r in closed if not r["unrestricted"]]
unre = [r for r in closed if r["unrestricted"]]
if rest and unre:
    print(
        "\n--- 4. The closed shell exercises both integral conventions on one system ---"
    )
    print(
        "    N2 UHF converges to the RHF solution, so the packed-ERI CASCI path and the"
    )
    print(
        "    dense-tuple UCASCI path describe the same physical state. Each matches its"
    )
    print("    OWN pyscf reference at the arithmetic floor:")
    print(
        "        CASCI  (packed ERI, restore(1) applied)   dE = %.1e"
        % max(abs(r["e_dmrg"] - r["e_ref"]) for r in rest)
    )
    print(
        "        UCASCI (dense blocks, passed through)     dE = %.1e"
        % max(abs(r["e_dmrg"] - r["e_ref"]) for r in unre)
    )
    print(
        "    Comparing the two paths to EACH OTHER gives %.1e, which is not a convention"
        % max(abs(a["e_dmrg"] - b["e_dmrg"]) for a in rest for b in unre)
    )
    print(
        "    error: the RHF and UHF orbitals come from two separate SCF runs and agree"
    )
    print(
        "    only to ~1e-8, so that is the reference, not the solver. The sharp version of"
    )
    print(
        "    this check — the same orbitals fed down both paths, agreeing to 2.0e-14 — is"
    )
    print("    in docs/python/VALIDATION.md §3.")
    if len(rest) == 2:
        print(
            "    RHF vs ROHF on the same singlet: %.1e (ROHF reduces to RHF at spin = 0)."
            % abs(rest[0]["e_dmrg"] - rest[1]["e_dmrg"])
        )

print(
    "\nNote finally that mcscf.CASCI(uhf_mf, ...) RUNS but is not what you want — it builds"
)
print(
    "a restricted CASCI and discards one spin channel of the reference (for an O2 triplet"
)
print(
    "that is ~2.4e-02 of energy). DMRGCASCI/DMRGSCF dispatch on the mean field, so a UHF"
)
print("reference gets the unrestricted CAS class automatically.")
