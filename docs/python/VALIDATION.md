# Validation — PySCF `fcisolver` interface (`exa_dmrg.scf`)

A pure-Python DMRGCI/DMRGSCF interface letting stock `mcscf.CASCI` / `CASSCF` / `UCASCI` /
`UCASSCF` drive the `compop` GPU DMRG engine, as [pyscf/dmrgscf](https://github.com/pyscf/dmrgscf)
does for Block/StackBlock.

- `src/exa_dmrg/pyscf/` — `DMRGCI` solver class + `DMRGSCF` / `DMRGCASCI` shortcuts
- the rest of `src/exa_dmrg/` (`launch`, `reorder`, `state`, `analysis`, ...) — everything
  that is not the fcisolver contract (see `docs/python/README.md` §2 for the split)
- `examples/python/dmrgscf_h8.py` (108 lines) — upstream dmrgscf self-test, adapted

Backend is **in-process**: it imports `exa_dmrg._core` lazily and keeps the session (and its MPS)
alive, so the RDMs and ⟨S²⟩ PySCF asks for afterwards are measured against the state that
produced the energy. `gpu=True` is passed explicitly to `q.Dmrg(...)` rather than left to
`COMPOP_GPU` (which session code paths ignore); when no rank sees a device, the engine computes
on the CPU.

## Environment

| | |
|---|---|
| host | `polaris-algorithmiq-fi`, Ubuntu 24.04, 20 cores, 2 × RTX 3090 (sm_86), driver 590.48.01 |
| build | `Release`, `EXA_DMRG_USE_CUDA=ON`, `EXA_DMRG_CUDA_ARCH=86`, CUDA 12.0.140, g++-12 (CXX + nvcc host) |
| python | 3.12.3, pyscf 2.14.0, numpy 2.5.1 |
| threads | `OMP_NUM_THREADS=4` |

## 1. Contract verified against the pyscf source

Every claim about the fcisolver contract was checked against the *installed* pyscf 2.14.0 before
writing code. All of it holds:

| claim | site in pyscf 2.14.0 |
|---|---|
| `kernel` gets `verbose=` as a **Logger**, plus `max_memory`/`ecore` kwargs | `casci.py:609` |
| PySCF **writes** `fcisolver.orbsym` | `casci.py:385` |
| PySCF **writes** `fcisolver.mol` | `casci.py:887` |
| `converged` mirrored via `getattr(..., None) is not None` | `casci.py:1172-1173` |
| `spin_square` wrapped in `try/except NotImplementedError` | `casci.py:955`, `mc1step.py:907` |
| restricted `approx_kernel(h1, h2, ncas, nelecas, ecore=, ci0=, tol=, max_memory=)` | `mc1step.py:1106` |
| `make_rdm12` called on whatever token `approx_kernel` returns | `mc1step.py:1092` |
| `absorb_h1e`/`contract_2e`/`pspace_size` reached **only** if `approx_kernel` is absent | `mc1step.py:1118-1127` |
| **unrestricted `approx_kernel(h1, h2, ncas, nelecas, ci0=ci0)[1]` — no `ecore`/`tol`/`max_memory`** | `umc1step.py:701` |
| UCASSCF uses `make_rdm12s` **exclusively**, never the spin-traced `make_rdm12` | `umc1step.py:262, 318, 628` |
| unrestricted `solve_approx_ci` has **no** `elif not (contract_2e and absorb_h1e)` fallback | `umc1step.py:704` |
| **`ucasci.get_h2eff` returns already-dense `(eri_aa, eri_ab, eri_bb)`** (does its own `restore(1)`) | `ucasci.py:396-422` |
| `spin_square` used as an *existence gate*, then PySCF computes ⟨S²⟩ itself via `make_rdm12s` | `ucasci.py:235-246` → `spin_op.py:121-124` |
| `mc2step` needs only `kernel` + `make_rdm12` — **never** `approx_kernel` | `mc2step.py:43, 71, 128` |

The last row was found while adapting the H8 example: `mc2step` is a *simpler* path for an
external solver than `mc1step`.

## 2. Mechanical contract test

Asserts §1 structurally, so a refactor cannot silently break the duck typing. Now a committed
gate — [tests/test_contract.py](../../tests/test_contract.py), 38 tests — and it needs **no GPU and no built extension** (`exa_dmrg._core` is imported
lazily inside `_solve`, after every guard below), so it runs in ~0.6 s and cannot be masked by
a build failure. Verified: with `CUDA_VISIBLE_DEVICES=""` all 38 pass and `exa_dmrg._core` is never
imported.

| check | result |
|---|---|
| 8 required members callable — `kernel`, `approx_kernel`, `make_rdm12`, `make_rdm12s`, `make_rdm1`, `make_rdm1s`, `spin_square`, `dump_flags` | OK |
| 11 forbidden members **absent** — `absorb_h1e`, `contract_2e`, `pspace_size`, `transform_ci_for_orbital_rotation`, `large_ci`, `states_large_ci`, `states_transform_ci_for_orbital_rotation`, `trans_rdm1`, `trans_rdm12`, `make_rdm123`, `nevpt_intermediate` | OK |
| 9 attributes exist **and predate the `_keys` freeze** — `mol`, `orbsym`, `nroots`, `weights`, `converged`, `spin`, `conv_tol`, `max_cycle`, `lindep` | OK |
| both `approx_kernel` call shapes bind (with and without `ecore`/`tol`/`max_memory`) | OK |
| `kernel` binds `verbose=<Logger>`, `max_memory=`, `ecore=` | OK |
| `lib.StreamObject.check_sanity()` silent after PySCF writes `orbsym`/`mol` | OK |
| `nroots > 1` passes every guard, as the attribute and as the `nroots` keyword, from both entry points | OK |
| RDM access with no retained MPS raises a clear `RuntimeError` (all five accessors) | OK |
| `want_s2 = False` raises `NotImplementedError`, which is the documented opt-out PySCF catches | OK |
| restricted ERI unpacked via `restore(1)`; unrestricted blocks passed through untouched; packed blocks on the UHF path rejected; wrong block counts rejected | OK |
| `_requests_symmetry` handles array `orbsym`, `wfnsym = 0`, string `groupname`, empty array | OK |
| `_unpack_nelec` for tuple, int, and int with `2Sz < 0` (β-rich) | OK |
| `gpu` is `True` by default **and** reaches the binding explicitly (never left to the environment) | OK |
| `_engine_kwargs()` drops unset gates rather than passing `None` over the engine's defaults | OK |
| `gpu_device = None` resolves to −1 with one rank and to the engine's choice (`"auto"`, one card per rank on each node) above one; explicit wins | OK |
| `DMRGSCF`/`DMRGCASCI` dispatch RHF → `CASSCF`/`CASCI` and UHF → `UCASSCF`/`UCASCI`, install the solver, forward `solver_kwargs` | OK |
| `DMRGCASCI` on a class with no `chkfile` attribute does not raise; `DMRGSCF` moves off the SCF's temp chkfile | OK |
| `exa_dmrg.scf.spin_square` matches `mcscf.spin_square`'s keyword signature and restores `ab_ovlp` even when the measurement raises | OK |
| `DMRGCI`'s first three parameters stay `(mol, max_bond, e_conv)` — the `DMRGCI(mol, 6, 8)` trap | OK |

Forbidden members must be **absent, not stubbed**: PySCF probes them with `getattr`, so a stub
that raises would pass the truthiness guard and then crash uncaught. Their absence is what routes
CASSCF away from dense CI algebra and lets `canonicalize` fall back to re-running CASCI. This is
also the regression the gate exists for — defining one breaks *nothing* that computes an energy,
so no other test would notice. Mutation-checked both ways: adding a `contract_2e` fails the two
`ForbiddenSurface` tests, and adding an attribute after the `_keys` freeze fails the
`check_sanity` test (which clears pyscf's `_warn_once_registry` first, or an earlier warning in
the same process would make it pass vacuously).

### 2b. Assumptions about pyscf itself

The same file turns the upstream facts this design rests on into assertions, so a pyscf upgrade
that changes one fails here with an explanation instead of as a wrong energy downstream.

| upstream claim | how it is asserted | result |
|---|---|---|
| `CASCI.get_h2eff()` returns a 4-fold-packed `(npair, npair)` ERI | shape check on a live `mcscf.CASCI` | OK |
| `UCASCI.get_h2eff()` returns **already-dense** `norb⁴` blocks — restoring them again corrupts H | shape check on a live `mcscf.UCASCI` | OK |
| `UCASCI.get_h1eff()` returns a 2-tuple | length check | OK |
| `solve_approx_ci` still short-circuits on `approx_kernel` — the single most load-bearing fact; without it DMRG-CASSCF cannot work at all | source inspection of `mc1step.CASSCF` *and* `umc1step.UCASSCF` | OK |
| `mcscf.spin_square` still omits `fcisolver`, which is why `exa_dmrg.scf.spin_square` exists | source inspection of `mcscf.addons.spin_square` | OK |

## 3. Numerical validation vs pyscf oracles (GPU engine)

H6 chain (0.9 Å) / STO-3G CAS(6,6) and O2 triplet / STO-3G CAS(6,6) at `2Sz = 2`.
`max_bond = 200`, `e_conv = 1e-9` — effectively exact on these fixtures.

| gate | oracle | result |
|---|---|---|
| `E(CAS)` | `fci.direct_spin1` | 8.9e-15 |
| `trace(dm1a)`, `trace(dm1b)` = 3.0 | exact | 4.4e-16, 8.9e-16 |
| `dm1a`, `dm1b` element-wise | `fci.direct_spin1.make_rdm12s` | 8.4e-09, 1.6e-08 |
| `dm2aa`, `dm2ab`, `dm2bb` element-wise | `fci.direct_spin1.make_rdm12s` | 8.2e-09, 1.6e-08, 1.6e-08 |
| `make_rdm12` spin trace (`dm2aa + dm2bb + dm2ab + dm2abᵀ`) | `fci.direct_spin1.make_rdm12` | 2.0e-08, 3.9e-08 |
| energy reconstruction `Σh·γ + ½Σg·Γ + ecore` | own energy | 1.2e-14 |
| ⟨S²⟩ of the H6 singlet | exact 0 | 0.0 (2S+1 = 1.000000) |
| DMRG-CASCI `e_tot` / `e_cas` | `mcscf.CASCI` | 8.9e-15 / 8.9e-15 |
| DMRG-CASSCF `e_tot` | `mcscf.CASSCF` | 8.9e-15 |
| **integral normalization**: CASCI (packed ERI) == UCASCI (dense tuples), closed shell | each other | 2.0e-14 |
| UCASCI `e_tot` (O2 triplet) | `mcscf.UCASCI` | 2.8e-14 |
| UCASSCF `e_tot` (O2 triplet) | `mcscf.UCASSCF` | 2.8e-11 |
| **⟨S²⟩ cross-check**: engine's `spin_square_general` port vs pyscf's, from our RDMs | each other | 8.9e-16 |

The integral-normalization row is the likeliest first bug in this kind of interface: it feeds one
closed-shell system through `CASCI` (4-fold-packed ERI, needs `restore(1)`) and through `UCASCI`
(already-dense tuples, must **not** be restored) and requires the same energy. A stray or missing
`restore(1)` changes the Hamiltonian and this catches it immediately.

The ⟨S²⟩ row compares two independent ports of `spin_square_general` — PySCF's, fed our
spin-resolved RDMs, against the engine's own via `measure_s2(ab_ovlp=CaᵀS_AO Cb)` — so agreement
gates both. On O2 the physical value is **2.002348** while the engine's cheap same-spatial-basis
value is **2.020484**; the interface deliberately passes no `ab_ovlp` inside `UCASCI`, because
PySCF already accounts for the α/β overlap there.

Wall clock: CAS(6,6) kernel 2.1 s · DMRG-CASCI 1.5 s · DMRG-CASSCF 4.3 s ·
UCASCI 1.1 s · UCASSCF 14.3 s.

## 4. The upstream dmrgscf example (H8, `symmetry = True`)

`examples/python/dmrgscf_h8.py` — the self-test from the bottom of dmrgscf's `dmrgci.py`,
H8 chain / STO-3G / CAS(4,4), point-group symmetry on, DMRG-CASSCF via `mc2step()`:

```
DMRGCI  = -4.22363983167398 CASCI  = -4.22363983163364
DMRGSCF = -4.23429069165237 CASSCF = -4.23429069038975
dE(CASCI)  = 4.03e-11
dE(CASSCF) = 1.26e-09
```

Both residuals are the two solvers' own convergence thresholds, not DMRG truncation: CAS(4,4) is
a 36-determinant singlet space, exact at any bond dimension. `dE(CASSCF)` is dominated by the
orbital optimization, and the DMRG run is the **lower** of the two.

Four Block-specific knobs of the original have no counterpart:

| dmrgscf | here |
|---|---|
| `settings.MPIPREFIX = ''` | no `settings` module — in-process, no child to launch |
| `mc.fcisolver.tol = 1e-9` | `mc.fcisolver.e_conv = 1e-9` |
| `mc.fcisolver.scheduleSweeps = []` | split apart — `max_bond`/`n_sweeps`/`warmup_bond`, `e_conv`, `noise` |
| `symmetry = True` | kept; ignored with a one-shot warning, engine targets `(N, 2Sz)` |

`symmetry = True` was kept deliberately — it is what makes PySCF write `fcisolver.orbsym`, and it
caught bug #2 below. For H8 the ground state is the irrep PySCF would pick anyway, so the energies
still match; on a system whose ground state is *not* the default `wfnsym`, a symmetry-restricted
CASCI and this solver would legitimately converge to different states.

## 5. Bugs found and fixed

Two in the deliverable, both found by running rather than reading:

1. **`AttributeError` in the chkfile move.** `CASCI` and `UCASCI` have **no** `chkfile` attribute
   at all (only `CASSCF` has one, and `UCASSCF` sets it to `None`), so dmrgscf's
   `if mc.chkfile == mc._scf._chkfile.name` pattern raises on the CASCI path. Now `getattr`-guarded.
2. **`ValueError: truth value of an array is ambiguous`** on any `symmetry = True` molecule.
   PySCF writes `orbsym` as a numpy **array** (`casci.py:385`), so the one-shot symmetry warning's
   `or self.orbsym` truthiness raised and killed `mc2step()`. Fixed with `_requests_symmetry()`,
   which handles arrays via `numpy.size`, strings via emptiness, and `wfnsym` via `is not None` —
   irrep 0 is a real request that `if wfnsym` would have silently swallowed.

Two more were defects in the validation harness itself, not the interface: an ill-posed
`ao2mo.restore(4)` on a non-4-fold-symmetric array, and an invalid O2 CAS choice
(`nelecas=(4,2)` with `ncas=6` gives a negative virtual count — `(5,3)` is valid).

## 6. On the ~1e-8 RDM residual, and determinism

The RDM rows above agree at ~1e-8 while the energies agree at ~1e-14. They were measured with
`dav_rtol` = 1e-7, the default at the time; the default is now 1e-6. That is **not** a
tolerance being scraped — it is the engine's Davidson residual threshold, `dav_rtol`.
Tightening it collapses the RDM agreement, while the energy barely moves,
because δE ~ (δψ)² is second order:

| `tuning={'dav_rtol': …}` | `dE` vs FCI | max abs `dm1a − fci` |
|---|---|---|
| 1e-7 (default then) | 1.78e-15 | 1.71e-08 |
| 1e-9 | 5.33e-15 | 2.19e-10 |
| 1e-11 | 3.55e-15 | 1.01e-12 |
| 1e-13 | 1.95e-14 | 1.33e-12 |

I first guessed this was pyscf FCI's own convergence and **checked instead of asserting**:
sweeping `fci.direct_spin1` `conv_tol` from 1e-10 to 1e-16 moves the residual not at all
(3.74e-08 at every setting). It is ours, and it is a knob, not a defect.

At the default 1e-6 the energy is exact to ~1e-14 and the RDMs agree to ~1e-7 (H₆ chain,
1.0 Å, STO-3G, CAS(6,6), M = 200, spin-summed RDMs):

| `tuning={'dav_rtol': …}` | `dE` vs FCI | max abs `dm1 − fci` | max abs `dm2 − fci` |
|---|---|---|---|
| 1e-5 | 1.11e-11 | 8.47e-07 | 1.67e-06 |
| 1e-6 (default) | 2.49e-14 | 5.69e-08 | 1.22e-07 |
| 1e-7 | −5.33e-15 | 1.29e-08 | 2.66e-08 |
| 1e-9 | −7.11e-15 | 3.28e-11 | 8.41e-11 |
| 1e-11 | −1.15e-14 | 1.24e-12 | 2.46e-12 |

Anyone needing RDM-quality beyond ~1e-7 — property evaluation rather than a CASSCF gradient —
should tighten `dav_rtol`. For CASSCF the default is still far below the orbital-gradient scale.

That bounds the accuracy of one orbital step, not which solution the optimization reaches. Where
the CASSCF has more than one stationary point, the RDM error can pick the other one, still
`converged`. H2O/STO-3G CAS(4,4) from RHF orbitals, `max_bond=16` (exact), on a GH200
([#168](https://github.com/Algorithmiq/exa-dmrg/issues/168)):

| `tuning={'dav_rtol': …}` | `e_tot` − pyscf CASSCF |
|---|---|
| 1e-6 (default) | 0 |
| 1e-7 | 0 |
| 1e-8 | **+23.65 mHa**, one active natural occupation 0.0014 instead of 0.0237 |
| 1e-9 | 0 |
| 1e-10 | 0 |

The effect is not monotone in `dav_rtol` and depends on the platform: the 1e-8 run reached
pyscf's solution on an A100 and a T4. pyscf's FCI path, with a looser FCI `conv_tol` or with
starting orbitals rotated by up to 1e-6, always reaches the same solution. Swapping FCI into the
`DMRGSCF` object reaches it too, so the cause is the solver's RDMs, not the wrapper. Check a
DMRG-CASSCF against `mcscf.CASSCF` on a small active space, or against a second run at another
`dav_rtol` on a large one.

Two supporting facts, both measured:

- **The engine is bit-deterministic through this interface.** Two `kernel()` calls on identical
  integrals in one process gave `dE = 0.0` and `max|Δdm1a| = 0.0` **exactly**.
- **Run-to-run variation in the RDM rows comes from PySCF, not the engine.** `mcscf.get_h1eff()`
  hashes differently on every process (three consecutive runs: `c870437870db47de`,
  `1033f42072619fcb`, `b06de410c94fe2a6`) while `ecore` is bit-stable — the RHF `mo_coeff`
  varies at ~1e-8 under threaded BLAS. Same code and a deterministic engine on slightly
  different integrals is why the residual reads 8e-9 in one run and 3.7e-8 in the next. All are
  far inside the 1e-6 gate.

## 7. Reproducing

```bash
# build and install into .venv (must NOT run under a restricted-write sandbox — artifacts silently vanish)
SKBUILD_CMAKE_DEFINE="EXA_DMRG_USE_CUDA=ON;EXA_DMRG_CUDA_ARCH=86;CMAKE_CXX_COMPILER=/usr/bin/g++-12;CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12" \
    just build

# the contract gate: needs no GPU and never imports the extension (~0.6 s)
OMP_NUM_THREADS=4 just test tests/test_contract.py

# everything, including the cases that solve — expect `83 passed` (no xfails)
OMP_NUM_THREADS=4 just test

# the H8 example (writes out-dmrgci / out-casscf into the cwd; both now gitignored)
mkdir -p /tmp/dmrgscf-h8 && cd /tmp/dmrgscf-h8
OMP_NUM_THREADS=4 <repo>/.venv/bin/python -u <repo>/examples/python/dmrgscf_h8.py

# the module's own built-in demo (H6 CAS(6,6) vs pyscf CASCI + CASSCF)
OMP_NUM_THREADS=4 uv run python -u -m exa_dmrg.pyscf.shortcuts
```

## 8. Scope — deliberately not in this change

All by design:

| dmrgscf feature | status | why |
|---|---|---|
| `nroots > 1`, `weights`, state-average | supported | up to 10 roots of one sector, state-averaged (`tests/test_state_average.py`) |
| state-specific | not state-specific | `state_specific_` runs `state + 1` roots state-averaged and keeps root `state` |
| point-group symmetry (`orbsym`, `wfnsym`, `irrep`) | ignored, warned | no irrep gate in compop |
| 3-/4-RDMs, `trans_rdm12`, NEVPT2 | unsupported | not in the engine; omitting `nevpt_intermediate` is what makes `mrpt.NEVPT(mc)` unavailable |
| in-process MPS restart | supported, opt-in | `DMRGCI.mps_restart`; reuses the retained chain across CASSCF macroiterations |
| dmrgscf's `fullrestart` | not implemented | it restarts from block2's MPS files; no portable on-disk format in C++ |
| `noise` | supported | per-sweep schedule; deterministic, no RNG |
| `twodot_to_onedot` | n/a | two-site only |
| S²-adapted (SU(2)) solve | never | SZ only — ⟨S²⟩ is *measured*, not imposed |
| running without a GPU | supported | a run where no rank sees a device computes on the host, on one rank or several |

Because the engine is SZ, a *restricted* CASSCF here is not spin-adapted either: it targets
`(N, 2Sz)` and can in principle land on a spin-contaminated solution an SU(2) code could not.
That is why `spin_square` is wired to a real measurement rather than dmrgscf's exact `S(S+1)`.

**Cost warning.** Without MPS restart, every CASSCF macroiteration pays a full warm-up, the full
sweep schedule *and* an exact RDM pass. Keep `mc.max_cycle_macro` modest, lean on
`approx_n_sweeps`, or prefer CASCI on already-good orbitals. `mc.verbose >= 4` additionally
measures ⟨S²⟩ every macroiteration — `want_s2 = False` opts out.

**Deviations from the original design, both intentional:** the 5-module package
(`protocol.py`/`server.py`/`settings.py`/`_fcistub.py`) is collapsed to one file, and the
`subprocess` backend is dropped — with no child process there is no wire format to encode. RDMs
are also **lazy** rather than eagerly computed alongside the energy; the original eager design
existed only because the npz protocol kills the MPS with the child process, which the in-process
backend does not.

**Follow-up work this change does not include:** the `subprocess` backend, and the GPU
coverage gap for `test_compop_{project,measure,rdm,conv}` — which construct
`Session` with a hardcoded `RunOptions{}` (`gpu=false`) and so still have no GPU gate on the
very surface this interface drives.
