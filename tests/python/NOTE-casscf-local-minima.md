# CASSCF local minima on O2 singlet — NOT a gpu-dmrg defect

**Verdict: this is a property of the system and of PySCF's orbital optimizer, not of the
`qops` engine or the `gpu_dmrg_scf` interface. It reproduces with PySCF alone, with no DMRG
anywhere in the loop.** Filed as a NOTE rather than an ISSUE for that reason. Contrast
[SOLVED-qops-rdm-atoms.md](SOLVED-qops-rdm-atoms.md), which *is* a real engine defect.

Investigated 2026-08-04 while adapting `pyscf/examples/mcscf/60-uhf_based_ucasscf.py`
(→ [examples/python/uhf_based_ucasscf.py](../../examples/python/uhf_based_ucasscf.py)).

## Symptom

On O2 / cc-pVDZ / `mol.spin = 0`, `UCASSCF(mf, 4, 6)` from a UHF reference: DMRG-CASSCF and
PySCF's own CASSCF sometimes converge to energies **~2.4e-02 apart**, with different ⟨S²⟩ —
and *either* code can be the one that finds the lower energy. Run to run, on the same
machine, from the same script.

```
* Singlet  pyscf    E(UCAS) = -149.578150557499   S^2 = 0.000000, 2S+1 = 1.000000
* Singlet  GPU-DMRG E(UCAS) = -149.602624652311   S^2 = 1.517863, 2S+1 = 2.659220
  dE = 2.45e-02    dS^2 = 1.52e+00    dw = 0.0e+00
```

The triplet case in the same script (`mol.spin = 2`, `UCASSCF(mf, 4, (4,2))`) is by contrast
**perfectly stable**: identical UHF every run and `dE ≈ 1.9e-10` on the CAS energy. So this
is specific to the singlet's orbital surface, not to the unrestricted path in general.

## The evidence that it is not ours

`mcscf.UCASSCF` only, no DMRG, tight SCF (`conv_tol = 1e-12`) and tight CASSCF
(`conv_tol = 1e-10`), two identical runs per process:

| process | run A | run B | dE(A,B) |
|---|---|---|---|
| 1 | −149.578150558 | −149.578150558 | 0.00e+00 |
| 2 | **−149.602624652** | **−149.602624652** | 0.00e+00 |
| 3 | −149.578150558 | −149.578150558 | 0.00e+00 |
| 4 | −149.578150558 | −149.578150558 | 0.00e+00 |

Two identical runs *within* a process always agree **exactly**. Across processes PySCF
alone lands in different basins. Our solver is not involved in that table at all.

## Root cause — two things stacked

**1. O2 has two UHF singlet solutions at this geometry**, and which one the SCF finds varies
between processes. Each leads to its own CAS minimum:

| UHF | ⟨S²⟩_UHF | → CAS | ⟨S²⟩_CAS |
|---|---|---|---|
| −149.472506 (spin-pure) | 0.000000 | −149.578151 | 0.00 |
| −149.472506 (spin-pure) | 0.000000 | −149.602625 | 1.52 |
| −149.529425 (spin-broken) | 1.024335 | −149.601639 | 2.99 |

Note the first two rows: the *same* UHF reference can still lead to either of two CAS minima.

**2. O2's π shell is degenerate**, so even for the spin-pure UHF solution the α and β
orbitals can differ by an arbitrary rotation *inside* the degenerate set. `max|Cα−Cβ|` has
been observed anywhere from 1.2e-06 to 4.9e+00 with ⟨S²⟩_UHF **exactly 0** in every case —
i.e. the physical state is identical and only the orbital representation moves.
`mcscf.UCASSCF` selects its active space by orbital ordering, so it inherits that
arbitrariness and can start from a genuinely different active space.

(Corollary worth remembering: **`max|Cα−Cβ|` is not a symmetry-breaking diagnostic** when
degenerate shells are present. Use `mf.spin_square()`.)

## What it is not

| ruled out | evidence |
|---|---|
| DMRG truncation | `dw = 0.0e+00`; `max_bond = 16` is the *exact* ceiling 4^(4/2) for a 4-orbital active space. A larger bond dimension cannot change anything. |
| the CI solver | CASCI at **fixed** orbitals agrees with PySCF to `0.00e+00`–`1.4e-14` (§1 of [comparison_pyscf_vs_GPU.py](../../examples/python/comparison_pyscf_vs_GPU.py)). |
| engine non-determinism | bit-identical on repeated runs from identical integrals in one process (`dE = 0.0`, max abs `Δdm1a` = 0.0). |
| wrong RDMs feeding the gradient | `Σh·γ + ½Σg·Γ + ecore == E` holds to ~1e-14 on these configurations. That failure mode is [SOLVED-qops-rdm-atoms.md](SOLVED-qops-rdm-atoms.md), and it is a *different* signature (Ha-scale residual at `dw = 0`). |
| a variational violation | when the two differ, the lower energy is the better CASSCF solution — CASSCF is a minimization. Neither run goes below the true minimum of the basin it is in. |

## What tighter settings do and do not fix

- **`mf.conv_tol = 1e-12` fixes a real, separate artefact.** At PySCF's default the UHF can
  stop with `max|Cα−Cβ| ≈ 1e-4`, sitting on the bifurcation; from there the two CASSCF
  implementations take slightly different first steps and the spurious gap is ~1e-2 instead
  of ~1e-10. Always converge the reference decisively before comparing.
- **`conv_tol = 1e-10` on the CASSCF** removes the ~1e-9 floor that would otherwise swamp
  any comparison (both optimizers stop at their own tolerance, ~1e-9 above the minimum).
- **Neither makes the singlet deterministic.** The basin choice is upstream of both knobs.
- **A larger `max_bond` cannot help** — see the table above.

## Getting a deterministic comparison

1. **Fix the active space explicitly** with `sort_mo` instead of letting orbital ordering
   pick it — see [defined_caslst.py](../../examples/python/defined_caslst.py).
2. **Compare CASCI at fixed orbitals**, which isolates the CI solver — the only quantity
   this interface is actually responsible for.
3. If you must compare CASSCF, converge the SCF to 1e-12 and check whether a difference is
   ~1e-9 (both at tolerance) or ~1e-2 (different minima) before drawing conclusions.

## Reproducer

PySCF only — this is the one that establishes the verdict:

```bash
for i in 1 2 3 4; do OMP_NUM_THREADS=4 python -c "
from pyscf import gto, mcscf, scf
mol = gto.M(atom=[['O',(0,0,0.7)],['O',(0,0,-0.7)]], basis='cc-pvdz', spin=0, verbose=0)
mf = scf.UHF(mol); mf.conv_tol=1e-12; mf.kernel()
a = mcscf.UCASSCF(mf,4,6); a.verbose=0; a.conv_tol=1e-10
b = mcscf.UCASSCF(mf,4,6); b.verbose=0; b.conv_tol=1e-10
print('%.9f  %.9f' % (a.kernel()[0], b.kernel()[0]))"; done
```

Both solvers side by side, with the classification and the ⟨S²⟩ breakdown:

```bash
OMP_NUM_THREADS=4 python -u examples/python/uhf_based_ucasscf.py 2>/dev/null
```

That example reports `-> same CASSCF solution` or `-> DIFFERENT LOCAL MINIMA … found the
LOWER` per case, so it never asserts an agreement it did not get.

## Also documented in

- [python/README.md](../../python/README.md) §8, "DMRG-CASSCF converged to a different
  energy than pyscf's CASSCF" — separates the ~1e-9 and ~1e-2 cases for someone who hits it
  in the wild.
- [examples/python/uhf_based_ucasscf.py](../../examples/python/uhf_based_ucasscf.py) —
  closing commentary, with the UHF → CAS branch table.
