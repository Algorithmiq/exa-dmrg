# FIXED — qops: RDMs inconsistent with the converged MPS (a retained-STATE defect)

> ## ✅ FIXED on the engine side, 2026-08-05
>
> **It was never a measurement defect.** The measurements faithfully described the retained
> MPS; the retained MPS was not the state the reported energy belonged to. Two causes, both
> in the sweep, fixed in `2c81126` (plus the edge-bond fix in `e968017`):
>
> 1. **A fully lossless warm-up produced no White transport in the first sweep.** The
>    lossless steps returned the empty "lossless marker" `BlockC`, which makes
>    `predict_forward`/`predict_backward` bail out — so *every bond solved from a cold
>    start*. Lossless steps now build the real sector-pure block-H eigenbasis isometry and
>    the first sweep transports like any other.
> 2. **The cold start itself seeded Davidson with a fixed-pattern xorshift vector**, which on
>    Li CAS(5,3) *converged* (residual < rtol) onto an excited eigenstate — FCI root 4 — that
>    every later sweep then reproduced self-consistently. Cold starts now seed the
>    lowest-diagonal basis state (the target's dominant determinant, O(1) ground-state
>    overlap) plus a small random admixture, identically on host and device.
>
> That explains every symptom recorded below, including the ones that looked like a
> measurement bug: exact energy (the *best-bond* energy was the ground state's), `dw == 0`,
> exact traces, a singlet reading ⟨S²⟩ = 2.000000 (a genuine triplet eigenstate was
> retained), Ha-scale `E_rec` errors equal to an *excitation energy*, and hypersensitivity to
> 1e-8 input perturbations (which flipped which eigenstate the cold start landed on).
>
> **Verification on this branch:** `repro_qops_rdm_atoms.py` exits **0** — all four atoms and
> the BeH2 bracket clean at every bond dimension. The three `expectedFailure` markers in
> `test_rdm1s.py` are removed (they now pass). 63/63 C++ gates, 83/83 python tests.
> `qops_rdm` gained the Li/def2-SVP CAS(5,3) and BeH2/6-31G CAS(4,4) fixtures as permanent
> regressions, so the C++ suite now covers the regime this issue lived in.
>
> **Kept as the historical record**, because the investigation below is what localised it —
> in particular the BeH2 bracket, which is now a suite gate, and the reconciliation of
> "bit-deterministic" with "flips between runs". The mechanism named below (degenerate/null
> ρ eigenvectors) was the *correlate*, not the cause: every affected case was one where the
> warm-up was fully lossless, which is exactly when the transport was missing.

Found 2026-08-04 while adapting `pyscf/dmrgscf/test/test_rdm1s.py` (Li/Be/N/F atoms) to
`gpu_dmrg_scf`. **Engine defect, not an interface defect** — the reproducer uses
`_dmrg_qops.Dmrg` directly, with no PySCF interface involved.

> **SCOPE CORRECTED 2026-08-04 (same day, later).** The filename and the original title said
> *atoms*. That is wrong: **molecules are affected too**, and the real trigger has been
> bracketed — see "The trigger, bracketed" below. `BeH2 / 6-31G CAS(4,4)` fails
> **deterministically** on fixed integrals and is now the minimal reproducer, replacing the
> atoms as the thing to debug against. The filename is kept only so existing links keep
> resolving; read it as `ISSUE-qops-rdm-measurement`.

**Runnable reproducer: `tests/python/repro_qops_rdm_atoms.py`** (self-contained; PySCF only as
integral source + FCI oracle; no DMRGCI/DMRGSCF involved). Exits 1 while the defect is present,
0 when fixed, 2 if a control regressed.

```bash
OMP_NUM_THREADS=4 PYTHONPATH=build python -u tests/python/repro_qops_rdm_atoms.py
```

Eight sections: the four atoms; **the BeH2 bracket** (section 1b — the deterministic minimal
case, clean at `bd ≤ 12` and broken at `bd ≥ 16` on one set of integrals); the controls (every
configuration the shipped code uses, restricted *and* the 5-block unrestricted path); the
truncation floor; the three ⟨S²⟩ routes; both `measure_sweep` modes; a `max_bond` scan; and
within-process determinism.

Because section 1b is deterministic, the script no longer depends on the atoms happening to
fail in a given process — it reports the defect reliably.

**The invariant test must be dw-aware.** A truncated MPS is only self-consistent to O(dw): on
H6 the residual tracks `dw` with ratio 2–4× across five decades (dw 2.6e-3 → 1.3e-6) and
collapses to 1.2e-14 the instant dw reaches 0. That is normal, not this defect. The defect's
signature is **dw == 0 with a Ha-scale residual** — 13+ decades above the truncation floor.
An earlier draft of this note wrongly cited "H6 at max_bond=16" as a molecular instance of the
defect; that case has dw = 5.3e-4 and a 1.3e-3 residual, i.e. pure truncation.

## Symptom

The sweep energy is exact, `dw == 0`, the 1-RDM traces are exactly the electron counts — and yet
the RDMs do not reconstruct the energy. The documented invariant
`Σh·γ + ½Σg·Γ + ecore == E` (docs/api.md, "energy reconstruction … is a suite gate") is violated
by **up to 15 Ha**:

Representative run (the *magnitudes* and *which* atoms fail both move between processes — see
"The trigger, bracketed" and "Reconciling …" below; Be and N fail consistently, Li has been
observed both broken at 2.1 Ha and clean at 6e-15 on the same input):

| system | max_bond | dE(sweep vs FCI) | dw | dE(E_rec vs sweep) | ⟨S²⟩ (exact) | max\|dm1−fci\| |
|---|---|---|---|---|---|---|
| N  / def2-SVP CAS(9,7), 2Sz=3 | 500 | 1.6e-13 | 0 | **1.53e+01** | 4.157 (3.75) | 0.99 |
| Be / def2-SVP CAS(6,4), 2Sz=0 | 500 | 2.1e-14 | 0 | **4.40e+00** | **2.000** (0.00) | 0.50 |
| Li / def2-SVP CAS(5,3), 2Sz=1 | 500 | 0.0 | 0 | **2.14e+00** | 0.750 (0.75) ✓ | 1.00 |
| F  / def2-SVP CAS(4,7), 2Sz=1 | 500 | 0.0 | 0 | 0.0 (clean) | 0.750 (0.75) | 0.0 |
| H6 / sto-3g CAS(6,6) *control* | 64–500 | 2e-14 | 0 | 2e-14 (clean) | 0.000 (0.00) | — |

Four things worth noting in that table:

- **Be, a singlet, reports ⟨S²⟩ = 2.000000** — exactly the triplet value, and `max|dm1−fci|`
  exactly 0.50. Suspiciously round numbers, i.e. a whole state/block being swapped rather than
  numerical drift. This has since held for **every** affected singlet: BeH2 2.000000, CO2
  2.000000, H2O 2.000000 when it fails. A failing singlet does not drift — it reads back as a
  triplet, which says the measurement is evaluating a different state in the same `(N, 2Sz)`
  sector rather than computing the right state badly.
- **Li has the *correct* ⟨S²⟩ (0.75) while its RDMs are off by 1.0 and E_rec by 2.1 Ha.** So
  ⟨S²⟩ is *not* a reliable canary for this defect — only the energy-reconstruction invariant
  catches every case.
- **The ⟨S²⟩ code itself is fine.** The sweep-pass value, `measure_s2(ab_ovlp=I)` and pyscf's
  `spin_op.spin_square_general` fed our RDMs agree to 3.6e-15 on every run. They are faithfully
  reporting a bad RDM.
- **`measure_sweep=0` additionally breaks particle-number conservation**: traces come out
  5.5385905814 / 2.0949182190 instead of 5 / 2. The default `measure_sweep=1` keeps the traces
  exactly integral while still getting the RDMs wrong. Two distinct failure modes, so whatever
  is wrong is upstream of both measurement strategies.

## What it is not

- **Not the measurement sweep.** Both `measure_sweep=1` (default) and `measure_sweep=0` (legacy
  post-hoc walk) are affected, with different wrong values.
- **Not the interface.** Reproduced through raw `q.Dmrg(...)`.
- **Not CPU-vs-GPU.** Runs with `gpu=True` and a confirmed device (VRAM peak 652 MiB).
- **Not truncation.** `dw == 0` and the energy is exact to ~1e-13, while the residual is
  Ha-scale. The truncation floor is characterised in the reproducer's section 3: residual
  ~2-4x dw, vanishing at dw == 0.
- **Not a trace/normalization slip.** `trace(dm1a)/trace(dm1b)` are exactly `(na, nb)`.

## The trigger, bracketed

**`BeH2 / 6-31G CAS(4,4)`, RHF orbitals, integrals fixed once, `max_bond` scanned.** The exact
ceiling for 4 active orbitals is `4**(4/2) = 16`:

| max_bond | 4 | 8 | 12 | **16** | 24 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| dw | 7.7e-15 | 5.6e-16 | 0 | 0 | 0 | 0 | 0 | 0 |
| dE(sweep vs FCI) | 3.6e-15 | 0.0 | 1.8e-15 | 1.8e-15 | 1.8e-15 | 1.8e-15 | 1.8e-15 | 1.8e-15 |
| residual | 1.8e-15 | 0.0 | 1.8e-15 | **2.60e-01** | **2.60e-01** | **2.60e-01** | **2.60e-01** | **2.60e-01** |
| ⟨S²⟩ (exact 0) | 0.000000 | 0.000000 | 0.000000 | **2.000000** | **2.000000** | **2.000000** | **2.000000** | **2.000000** |

This is the sharpest statement available: same system, same integrals, the energy exact
throughout, and the defect switching on **exactly at the bond dimension where the retained basis
reaches the full dimension of the space** — and staying on for every larger one, at a bit-identical
wrong value.

So the trigger is not "atoms". It is **retaining ρ eigenvectors whose eigenvalues are zero or
degenerate**. Past the point where the state's Schmidt rank is exhausted, the decimation keeps
null-space vectors; their basis within the degenerate (zero) block is arbitrary. The *energy* is
invariant under a rotation inside such a block — the measurement path is not. Repeated eigenvalues
from spatial symmetry (an atom's p shell, a linear molecule's π shell) do the same thing without
needing the null space at all, which is why the atoms fail at every bond dimension tried.

Molecule survey, raw engine, fixed integrals, each at its exact ceiling:

| system | residual | ⟨S²⟩ (exact) | |
|---|---|---|---|
| BeH2 / 6-31G CAS(4,4) | **2.60e-01** | **2.000000** (0.00) | linear, degenerate π |
| CO2 / 6-31G CAS(4,4) | **3.18e-01** | **2.000000** (0.00) | linear, degenerate π |
| C2H2 / 6-31G CAS(4,4) | 0.0 | 0.000000 (0.00) | linear — but clean |
| H2O / 6-31G CAS(6,6) | 1.4e-14 | 0.000000 (0.00) | clean here; see below |
| OH / 6-31G CAS(6,7) | 2.8e-14 | 0.750000 (0.75) | clean here; see below |
| N2 / 6-31G CAS(6,6) | 1.4e-14 | 0.000000 (0.00) | clean |
| O2 / 6-31G CAS(6,8) | 0.0 | 2.000000 (2.00) | clean |

Degeneracy is necessary but not sufficient — C2H2 is linear and clean — so the arbitrary basis
choice is sometimes benign.

## Reconciling "bit-deterministic" with "flips between runs"

Both are true, and the distinction matters for anyone trying to reproduce this.

- **On byte-identical integrals the engine is bit-identical.** Verified by hashing: 6 raw
  `q.Dmrg` runs in one process on the same `h1e`/`g2e` buffers gave the same energy to all
  digits, the same `sha1(dm1a)`, the same residual and the same ⟨S²⟩ — for BeH2 (all six wrong,
  identically) and for H2O (all six clean). Bit-determinism, the repo's guaranteed property, is
  intact. BeH2 also reproduces **across** processes (2.60e-01 at every bond ≥ 16 in two
  independent runs), because its integrals come out the same each time; that is what makes it
  usable as a gate rather than a coin flip.
- **Through PySCF the same script flips run to run.** `mcscf.get_h1eff()` is not bit-reproducible
  — pyscf's `mo_coeff` varies at ~1e-8 between SCF solutions (characterised in
  python/VALIDATION.md §6). A perturbation that small cannot move the energy, but it *reselects*
  the arbitrary basis inside a degenerate ρ block, and the measurement follows it from correct to
  0.3 Ha wrong. Measured through `gpu_dmrg_scf`, over 6 trials each: H2O/6-31G CAS(6,6) failed
  4/6, CAS(4,4) 5/6, OH/6-31G ROHF 1/6, and the raw-engine version of the very same H2O case is
  clean. Hypersensitivity to a 1e-8 input change *is* the degeneracy signature.

The earlier `max_bond` scan on the N atom — clean at 300, broken at 128/256/400/500, and not
stable across processes — is the same effect seen before the mechanism was understood.

## Reproducer

**Use this one.** BeH2 fails deterministically and brackets itself: `max_bond=12` is clean and
`max_bond=16` is broken on the same integrals, so a fix is confirmed by the second call starting
to agree with the first.

```python
import numpy as np, sys; sys.path.insert(0, 'build')
import _dmrg_qops as q
from pyscf import ao2mo, fci, gto, mcscf, scf

mol = gto.M(atom='Be 0 0 0; H 0 0 1.3; H 0 0 -1.3', basis='6-31G', verbose=0)
mf = scf.RHF(mol); mf.conv_tol = 1e-12; mf.kernel()
mc = mcscf.CASCI(mf, 4, 4); mc.verbose = 0
h1e, ecore = mc.get_h1eff(); h1e = np.ascontiguousarray(h1e)
g = np.ascontiguousarray(ao2mo.restore(1, mc.get_h2eff(), 4))
e_fci = fci.direct_spin1.kernel(h1e, g, 4, mc.nelecas, ecore=float(ecore))[0]

for bond in (12, 16):                       # 16 == 4**(4//2), the exact ceiling
    drv = q.Dmrg(h1e, g, float(ecore), 4, 0, gpu=True)
    e, dw = drv.compute(bond, 8, e_conv=1e-10)
    d1a, d1b = drv.make_rdm1(); aa, ab, bb = drv.make_rdm2()
    e_rec = (np.einsum('pq,pq->', h1e, d1a + d1b)
             + 0.5*np.einsum('pqrs,pqrs->', g, aa + bb + ab + ab.transpose(2, 3, 0, 1))
             + float(ecore))
    print('bd %3d: E %.13f  dE(FCI) %.1e  dw %.0e | residual %.2e | <S^2> %.6f (exact 0)'
          % (bond, e, abs(e - e_fci), dw, abs(e_rec - e), drv.measure_s2()))
    drv.cleanup()
# bd  12: ... residual 1.78e-15 | <S^2> 0.000000
# bd  16: ... residual 2.60e-01 | <S^2> 2.000000   <- same state, same integrals
```

The original atom reproducer, kept because it is the case the four `test_rdm1s` gates cover:

```python
mol = gto.Mole(atom='N 0 0 0', basis='def2-SVP', spin=3, verbose=0).build()
mf = scf.ROHF(mol).run()
mc = mcscf.CASCI(mf, 9, 7); mc.verbose = 0
h1e, ecore = mc.get_h1eff(); h1e = np.ascontiguousarray(h1e)
g = np.ascontiguousarray(ao2mo.restore(1, mc.get_h2eff(), 9))
e_fci = fci.direct_spin1.kernel(h1e, g, 9, mc.nelecas, ecore=float(ecore))[0]

drv = q.Dmrg(h1e, g, float(ecore), 7, 3, gpu=True)
e, dw = drv.compute(500, 8)
dm1a, dm1b = drv.make_rdm1(); a, ab, bb = drv.make_rdm2()
e_rec = (np.einsum('pq,pq->', h1e, dm1a + dm1b)
         + 0.5*np.einsum('pqrs,pqrs->', g, a + bb + ab + ab.transpose(2, 3, 0, 1)) + float(ecore))
print('E      %.12f  dE(FCI) %.2e  dw %.2e' % (e, abs(e - e_fci), dw))
print('E_rec  %.12f  dE       %.2e   <- must be ~1e-14' % (e_rec, abs(e_rec - e)))
print('traces %.10f %.10f   <S^2> %.6f (exact 3.75)' % (dm1a.trace(), dm1b.trace(), drv.measure_s2()))
```

## Why the existing suite misses it

`tests/data/{h2,h4,n2,n3}_sto3g.fcidump` are molecules with no degenerate valence shell, and the
RDM gates (`test_qops_rdm`, `test_qops_measure`) run them at **modest bond dimensions** — i.e. on
the clean side of the bracket above, where ρ is still full-rank. Nothing in the suite pairs a
degenerate active space with a bond dimension at or above the exact ceiling, which is exactly the
combination that fires.

Also relevant: those four session tests construct `QopsOptions{}` (`gpu=false`) and have no `_gpu`
variant, so the GPU RDM path has no gate at all (plan.md §0.3) — this defect sits squarely in that
hole.

A gate that would have caught it: any fixture run at `max_bond >= 4**(K/2)`, asserting the
energy-reconstruction invariant. That is cheap (the space is tiny by construction) and it is the
one regime currently untested.

## Impact

`make_rdm12` is what `mcscf.CASSCF` consumes for its orbital gradient (mc1step.py:1092), so on an
affected active space DMRG-CASSCF would be driven by wrong RDMs while reporting a plausible
energy. Two mitigating and two aggravating facts:

- **Production runs are the safe regime.** A large CAS with `max_bond` far below the exact
  requirement keeps ρ full-rank, and no null space is retained. Every clean row above is either
  that or a non-degenerate system.
- **`dw > 0` has been clean in every observation.** In the bracket table the defect appears only
  once `dw` has reached exactly 0.
- **But small active spaces are the common case for CASSCF**, and a user picking
  `max_bond = 4**(ncas//2)` to be "exact" is deliberately choosing the failing regime. Several
  examples in this repo do exactly that, which is why they now self-check.
- **The energy gives no warning.** It is exact to ~1e-14 in every failing case, so nothing short
  of the invariant (or an external RDM oracle) distinguishes a good run from a bad one.

**Measured propagation into a gradient.** `mc.nuc_grad_method().kernel()` consumes `make_rdm12`,
so it inherits this directly. N2/6-31G CAS(4,4), same geometry, `dz` component:

| | grad_z | vs pyscf |
|---|---|---|
| pyscf CASCI (oracle) | +0.0619053302 | — |
| DMRG-CASCI, invariant clean (bd 8/12/16/64) | +0.0619053307…13 | 4.9e-10 … 1.1e-09 |
| DMRG-CASCI, a run where the defect had fired | **+0.4915328780** | **4.30e-01** |

A **7× wrong force** with the energy still exact to 1e-14 and `dw = 0`. The gradient path itself
is fine — it agrees at every bond dimension when the invariant holds — which makes this purely a
downstream consequence, and the clearest statement of why the defect matters: geometry
optimization or any property built on the RDMs would go silently wrong, not visibly wrong.

Audited clean across **independent processes** (not same-process repeats, which are bit-identical
and therefore only one sample): N2/ccpvdz CAS(4,4) bd=1000, H8/sto-3g CAS(4,4) bd=1000,
H6/sto-3g CAS(6,6) bd=200, O2/sto-3g CAS(6,6) bd=200 — 4 processes each, 16/16 clean — plus the
genuinely unrestricted 5-block path (O2 triplet and closed-shell N2, CAS(6,6) bd=200) — 3 processes
each, 6/6 clean, residual ≤ 2.8e-14. Re-audited 2026-08-04 through `gpu_dmrg_scf` at the exact
ceiling, 6 trials each: N2/6-31G CAS(6,6) and O2/6-31G CAS(6,8) clean 18/18 across RHF, ROHF and
UHF references; OH/6-31G CAS(6,7) 3/18 failures. So the shipped N2 and O2 gates are on solid
ground and the OH case is not.

## Suggested first look

`decimate_sys_bs` / `decimate_env_bs` in `src/qops/renorm_bs.cpp` (per-sector ρ + per-sector
`eigh`) and how the resulting `BlockC` isometries are consumed by `rdm.cpp` / `measure.cpp`.

The bracket points at the null space specifically. When the requested `M` exceeds a sector's
actual rank, what fills the remaining columns of `BlockC` — arbitrary `eigh` output for
zero eigenvalues, or something not orthonormalised at all? The energy path contracts those
columns against amplitudes that are zero, so it cannot see the difference; the measurement path
evidently uses the isometry in a way that assumes more (a completeness or gauge property the
decimation does not guarantee once eigenvalues repeat). Worth checking whether truncating a
sector's kept count to its numerical rank makes the whole class of failures disappear — if it
does, that is both the diagnosis and a candidate fix.
