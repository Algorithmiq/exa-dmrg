# qops: `make_rdm1`/`make_rdm2` inconsistent with the converged MPS on atomic active spaces

Found 2026-08-04 while adapting `pyscf/dmrgscf/test/test_rdm1s.py` (Li/Be/N/F atoms) to
`gpu_dmrg_scf`. **Engine defect, not an interface defect** — the reproducer uses
`_dmrg_qops.Dmrg` directly, with no PySCF interface involved.

**Runnable reproducer: `tests/python/repro_qops_rdm_atoms.py`** (self-contained; PySCF only as
integral source + FCI oracle; no DMRGCI/DMRGSCF involved). Exits 1 while the defect is present,
0 when fixed, 2 if a control regressed.

```bash
OMP_NUM_THREADS=4 PYTHONPATH=build python -u tests/python/repro_qops_rdm_atoms.py
```

Seven sections: the four atoms, the controls (every configuration the shipped code uses,
restricted *and* the 5-block unrestricted path), the truncation floor, the three ⟨S²⟩ routes,
both `measure_sweep` modes, a `max_bond` scan, and within-process determinism.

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

Representative run (the *magnitudes* and *which* atoms fail both move between processes —
see "Deterministic, but erratic" below; Be and N fail consistently, Li has been observed both
broken at 2.1 Ha and clean at 6e-15 on the same input):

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
  numerical drift.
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

## Deterministic, but erratic in the inputs

Within one process on identical integrals the engine is **bit-identical** (`dE = 0.0`,
`max|Δdm1a| = 0.0`, `Δ⟨S²⟩ = 0.0`) — so bit-determinism is intact and the wrongness is systematic
per input, not noise.

What *is* erratic is the dependence on incidental parameters. The `max_bond` scan on N is
**non-monotonic**:

| max_bond | 128 | 256 | 300 | 400 | 500 |
|---|---|---|---|---|---|
| dE(E_rec) | 1.52e+01 | 1.55e+01 | **5.7e-14 (clean)** | 1.54e+01 | 1.53e+01 |

Clean at 300, broken either side of it, with `dw == 0` and the energy exact to ~2e-13 throughout.
**That table is not stable either**: a later process had bd=300 broken at 1.55e+01 and Li clean at
6e-15. Across processes the outcome tracks the ~1e-8 run-to-run variation in pyscf's ROHF
`mo_coeff`. So neither "which bond dimensions" nor "which atoms" is a fixed property — only
"atoms with degenerate shells are affected, molecular controls are not" has held up over ~20 runs.

A correct result that appears and disappears under changes which cannot affect the physics is the
signature of a **degenerate density-matrix eigenvalue**: atoms have degenerate p shells, so
per-sector ρ has repeated eigenvalues, the decimation's eigenvector choice inside a degenerate
block is arbitrary, and something downstream depends on that arbitrary choice. The energy is
invariant under a rotation within a degenerate block; the measurement path evidently is not.

Consistent with that reading: the H6 chain — no spatial degeneracy — is clean at every bond from
64 to 1000, while three of four *atoms* fail.

## Reproducer

```python
import numpy as np, sys; sys.path.insert(0, 'build')
import _dmrg_qops as q
from pyscf import ao2mo, fci, gto, mcscf, scf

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

`tests/data/{h2,h4,n2,n3}_sto3g.fcidump` are molecules, not atoms, and the RDM gates
(`test_qops_rdm`, `test_qops_measure`) run them at modest bond dimensions. No fixture has a
degenerate-p-shell active space. Also relevant: those four session tests construct
`QopsOptions{}` (`gpu=false`) and have no `_gpu` variant, so the GPU RDM path has no gate at all
(plan.md §0.3) — this defect sits squarely in that hole.

## Impact

`make_rdm12` is what `mcscf.CASSCF` consumes for its orbital gradient (mc1step.py:1092), so on an
affected active space DMRG-CASSCF would be driven by wrong RDMs while reporting a plausible
energy. In production (large CAS, `max_bond` far *below* the exact requirement) ρ is full-rank and
this should not trigger — but small active spaces are exactly where a CASSCF on a handful of
orbitals lives, so it is not a corner case that can be waved off.

Audited clean across **independent processes** (not same-process repeats, which are bit-identical
and therefore only one sample): N2/ccpvdz CAS(4,4) bd=1000 and H8/sto-3g CAS(4,4) bd=1000 and
H6/sto-3g CAS(6,6) bd=200 and O2/sto-3g CAS(6,6) bd=200 — 4 processes each, 16/16 clean — plus the
genuinely unrestricted 5-block path (O2 triplet and closed-shell N2, CAS(6,6) bd=200) — 3 processes
each, 6/6 clean, residual <= 2.8e-14. That covers every system the committed `gpu_dmrg_scf` tests,
example, and validation report depend on.

## Suggested first look

`decimate_sys_bs` / `decimate_env_bs` in `src/qops/renorm_bs.cpp` (per-sector ρ + per-sector
`eigh`) and how the resulting `BlockC` isometries are consumed by `rdm.cpp` / `measure.cpp`. The
energy path is insensitive to a rotation within a degenerate ρ block; the measurement path
evidently is not, which suggests a basis/gauge assumption in the measurement that the decimation
does not guarantee.
