# Validation — PySCF `fcisolver` interface (`exa_dmrg`)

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
`COMPOP_GPU` (which session code paths ignore); no CPU-DMRG fallback.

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
| `exa_dmrg.spin_square` matches `mcscf.spin_square`'s keyword signature and restores `ab_ovlp` even when the measurement raises | OK |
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
| `mcscf.spin_square` still omits `fcisolver`, which is why `exa_dmrg.spin_square` exists | source inspection of `mcscf.addons.spin_square` | OK |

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
| running without a GPU | unsupported | GPU-only by design |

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

## 9. The test suite

How to run the suite, what each file gates, and how the defaults it pins were measured.

```bash
OMP_NUM_THREADS=4 just test       # pytest over tests/, after `just build`
```

Expect one `xfailed` and no failures — occasionally with one or two *skips* from
`test_convergence_analysis.py`, whose trap cells are only deterministic single-threaded: the
last-bit integral drift of #6 can move the fixed point those tests are about, so they skip with
a reason rather than assert flakily. `just test` puts every file in one process, where
`test_noise_escape.py`'s module-level `lib.num_threads(1)` happens to pin pyscf for everything
collected after it, and `MKL_NUM_THREADS` is left alone. The three `xfail`s that
used to live in `test_rdm1s.py`
were a **retained-state engine defect**, fixed 2026-08-05. Those four atoms are the regression
gate. The one remaining `xfail` is deliberate and open: it is `KnownTrap` in
`test_truncated_convergence.py`, which pins issue #5 in the noise-free configuration it was
measured in — `noise` escapes it (see below), the xfail records what happens without one. Cases that drive the engine skip themselves cleanly when no CUDA device is
present, so the suite stays green on a GPU-less machine.

Two families of pytest gate, split by what they need:

| gate | needs | what it covers |
|---|---|---|
| `tests/test_contract.py` | nothing — no GPU, **no built extension** | the fcisolver contract: required members, forbidden ones absent, every upstream call shape binds, the guards, both integral conventions |
| the other `tests/test_*.py` | the extension; a GPU for most cases | everything that actually solves — RDM conventions, N2 CAS(4,4) vs dmrgscf's published reference, the engine gates, the truncated regime, and the stock-PySCF driver surfaces end to end |

`just test tests/test_rdm1s.py` runs one file. pytest collects `tests/test_*.py`, so a new test
file needs no registration. The files whose cells sit near basin boundaries need the #6 integral
drift pinned out, so run them at `OMP_NUM_THREADS=1`; `test_engine_gates.py` is the deliberate
exception at 4, since one of its cases *is* the sentinel watching for that drift.

**Driver surfaces** ([tests/test_mcscf_drivers.py](../../tests/test_mcscf_drivers.py))
cover what PySCF does *after* the CI solve — `cas_natorb`, `canonicalize`, `analyze`,
`as_scanner`, `density_fit`, `frozen`, `get_grad` — all of them fed by our RDMs, none of
them failing loudly when a convention drifts. Four things that file records:

* **Four unrestricted surfaces are unimplemented in PySCF itself**, not here:
  `UCASCI.cas_natorb` raises `RuntimeError('TODO: UCAS natural orbitals')`
  (`mcscf/addons.py:785`); `UCASCI` inherits the restricted `canonicalize`, which assumes an
  int `ncore` and dies on the tuple; `UCASSCF` has no `get_grad` at all; and
  `UCASSCF.density_fit().kernel()` dies in `mcscf/df.py:307` on `nao, nmo = mo.shape`, which
  cannot unpack an (α, β) `mo_coeff`. Each is asserted against stock PySCF too, so an upstream
  fix surfaces as a failure rather than a dead test.
* **Density fitting reaches the solver by two routes, and the dispatch order is
  load-bearing.** `mc.density_fit()` and a density-fitted mean field both end at
  `DFCASSCF`/`DFCASCI`, and neither changes what we receive — DF rebuilds the active-space ERI
  but keeps the same 4-fold packed `(npair, npair)` layout, so `_normalize_integrals` is
  already right. The hazard is on the unrestricted side, and it is an *asymmetry in what PySCF
  announces*. Going unrestricted → conventional is announced: `mcscf.UCASSCF`/`UCASCI` call
  `mf.undo_df()` and warn, because DF-UCASSCF does not exist. Going UHF → restricted is not:
  `mcscf/__init__.py:188` is a bare `mf.to_rhf()`, so `mcscf.DFCASSCF` swallows a UHF reference
  and solves a spin-restricted problem — 16 mHa from the correct answer on O2 triplet
  CAS(4,2+2), with nothing printed at any verbosity. That is why `DMRGSCF`/`DMRGCASCI` test
  `isinstance(mf, scf.uhf.UHF)` **before** `with_df`. Swapping those two branches is a silent
  wrong number, and it is gated.
* **`make_rdm1` spin-traces where PySCF's UHF-FCI solver refuses to.** `direct_uhf.make_rdm1`
  raises `ValueError: Spin trace for UHF-FCI density matrices.` because α and β RDMs sit in
  different orbital bases for a UHF reference; ours returns the trace by design. Harmless
  today — the unrestricted driver path uses `make_rdm12s` exclusively — but it is why
  `canonicalize` gets further with our solver before failing, and it is pinned.
* **DMRG-CASSCF needs a well-behaved orbital surface.** With `mps_restart` off (the default)
  every macroiteration is a fresh DMRG run and the CI update is not perfectly smooth. On
  N2/STO-3G CAS(4,4) the optimizer was still 4.7e-03 above PySCF with `|grad| = 1.7e-03`
  after 12 macroiterations; on N2/cc-pVDZ CAS(4,4) plain, DF and frozen CASSCF all converge
  to within 1.4e-09 with `|grad| ~ 3e-06`. Pick the reference accordingly before concluding
  anything from a CASSCF comparison.

**The multi-state boundary**
([tests/test_multistate_boundary.py](../../tests/test_multistate_boundary.py))
gates the ways PySCF can ask for more than one solve covers, each of which would fail
*silently* rather than loudly. `state_average_mix_()` with one root per solver must keep
working and stay exact; `fix_spin_()` must raise (see `docs/python/README.md` §8); a symmetry request must warn
exactly once per run and still give the right energy. Several roots of one sector
(`nroots`, `state_average_()`) are [tests/test_state_average.py](../../tests/test_state_average.py)'s.
Two notes from building it:

* The symmetry warning lands on the **driver's** stdout at the **driver's** verbosity, not
  the solver's — `CASCI` passes its own Logger as the `verbose` kwarg and
  `logger.new_logger` returns a Logger argument unchanged. Setting `fcisolver.verbose = 4`
  under a quiet `mc` shows you nothing.
* That file uses `symmetry='D2h'` rather than the natural Dooh on purpose. Under Dooh this
  CAS(4,4) takes half of a 2D irrep and pyscf's own symmetry-adapted FCI refuses it
  (`PointGroupSymmetryError: Incomplete 2D-irrep orbitals`). Our solver proceeds, since
  ignoring irreps is what it does — leaving nothing to compare against.

**Engine gates** ([tests/test_engine_gates.py](../../tests/test_engine_gates.py))
are worth calling out, because `test_contract.py` only proves the gate kwargs are *accepted*
— a signature check passes just as well if `_engine_kwargs()` drops one on the floor. That
file sets each gate, runs a real solve, and holds it to what the gate promises: `ooc`,
`ab_offload`, `form_resident`, `no_compshell` and a 1-rank `comm` must be **bit-identical**
to the default (`==` on the energy, exact 0 on the RDMs); `dav_rtol` must move the result by
the documented amount. Chunk budgets (`gpu_chunk_doubles`, `plan_batch`) are deliberately gated only on
  correctness, never bit-identity — different chunk boundaries are allowed to change FP
  summation order.

**The truncated regime**
([tests/test_truncated_convergence.py](../../tests/test_truncated_convergence.py))
is the newest file and closes the suite's largest blind spot. Every *other* physics gate pins
`max_bond` at `4**(ncas//2)` or above, where the MPS spans the full CI space: `dw` is 0, the
energy is exact, and two sweeps converge it. In that regime DMRG is an expensive exact
diagonalization, so nothing that only breaks under approximation can be seen — and three
defects were living there at once: issue #5, the sweep-cap defaults (`docs/python/README.md` §8), and the dw-aware
tolerance in `_common.rdm_tolerance`, which was written for truncated states and had never
run with `dw > 0`. The file gates four things on H2O/6-31G CAS(8,6) below its ceiling:

* **E(M) is monotone non-increasing and converges to CASCI.** Variationally the M-manifold
  sits inside the M'-manifold for M' > M, so a *rise* is not truncation error — it means the
  larger-M run converged to a worse stationary point.
* **The measurement layer with `dw > 0`** — the energy-reconstruction invariant inside
  `50*dw` (and *not* trivially inside it: `residual/dw` is 2-3 here, which is what pins that
  50 to something measured), RDM traces and the `Sum_r dm2[p,q,r,r] = (N-1) dm1[p,q]`
  identity exact despite truncation, and the entropy family consistent.
* **The sweep schedule is observable** at M=8: a 2-sweep cap reports `converged = False` and
  costs 2.9 mHa, and a tighter `e_conv` buys more sweeps and a lower energy. At the ceiling
  none of that is measurable, which is exactly why the bad defaults survived.
* **`KnownTrap`** pins issue #5 with stretched N2/STO-3G CAS(6,6), where M=64 converges to a
  state 5.4e-02 above exact CI with `dw = 0.000e+00` and `converged() == True`. The
  monotonicity test there is an `expectedFailure` on purpose, so it turns into a suite
  *failure* the day the default changes rather than sitting silent like a skip. The rest of
  the class passes and characterizes the trap — including the one diagnostic that fires
  without a reference: `<S^2>` comes out **12** (S = 3, a septet) in a 2Sz = 0 run.

**The knob that decides all of this is `warmup_bond`, and it moves the trap rather than
removing it.** `warmup_bond = 0` (the default) makes the engine *seed the warm-up at
`max_bond`*, handing the sweep the full variational manifold at the first bond. Changing the
seed changes which fixed point the sweep finds, by a lot. Measured at M = 64:

| cell | clean seeds | trapped seeds |
|---|---|---|
| N2/STO-3G CAS(6,6) r=2.0 | **8, 16** | 24, 32, 40, 48, 56, 64, max → +5.41e-02, `<S²>` = 12.0 (septet) |
| OH/6-31G CAS(7,6) | **56, 64, max** | 8, 16, 24, 32, 40, 48 → +2.64e-03 |
| N2/cc-pVDZ CAS(10,10) r=2.0 | **none** | best 48 at +3.31e-03; max → +7.73e-02, `<S²>` = 12.0 |

The first two rows have **disjoint** clean sets — {8, 16} against {56, 64, max} — so no seed
rule is safe in general, and the third cell traps at every seed tried. `warmup_bond` was
therefore **left at its default of 0**; treat a second run at a different seed as a *trap
diagnostic*, not as a cure. (Aborted experiment: defaulting to `min(max_bond, max(16,
max_bond//8))` fixed both stretched-N2 cells and broke the OH doublet gate in
`test_spin_multiplicities.py` by 2.6e-03.)

The remedy is `DMRGCI.noise`, a per-sweep perturbative schedule — deterministic (operator- and
hash-built, no RNG), so bit-reproducibility survives:

```python
mc.fcisolver.noise = (
    [1e-3] * 4 + [1e-4] * 2 + [1e-5] * 2
)  # sweep s at noise[s]; the rest clean
```

It fixes the OH/6-31G CAS(6,7) band that nothing else here could: +2.64e-03 at M = 16/32/40
without it, CASCI to 1.4e-14 with that schedule at every rung — and the already-clean rungs
(24, 48) stay clean. It applies to every path a solve can take — cold,
`mps_restart`, `ci_guess`, and the `'fiedler-mi'` probe — and its final sweep is always clean,
or the retained MPS would come off a noisy sweep and not be the optimum of its own basis: the
engine cuts a longer schedule to `n_sweeps - 1` entries, and `kernel()` refuses one that is not
SHORTER than `n_sweeps` (refused, not warned). Detection did not improve: `analyze_convergence` still cannot see the trap
that the schedule removes.

**How it combines with the two starting guesses was measured, and the two answers differ.** With `ci_guess`
it composes — N2/STO-3G, all 10 orbitals, M = 16, distance to FCI:

| | no schedule | with schedule |
|---|---|---|
| cold | +2.998e-01, 7 sweeps | +4.341e-02, 6 sweeps |
| `ci_guess = 'cisd'` | +1.166e-02, 4 sweeps | +1.083e-02, 4 sweeps |

The schedule improves the cold run 7x and still does not catch the trial one. It composes with
`mps_restart` too, but the first measurement said otherwise and the correction is the useful
part. On N2/cc-pVDZ CAS(10,10) at r = 2.0, M = 64 the trial column came back in a quintet
(+2.9e-02, `<S²>` = 6.00) at every amplitude from 1e-3 to 1e-6. Noising one solve at a time
shows the restart is not the cause: with noise on the **restart only** it lands +2.390e-03,
`<S²>` = 0 — just below the noiseless restart's +2.406e-03. The quintet is produced by the
ordinary `compute()` on the unrotated Hamiltonian, before any MPS is reused, and the restart
transports it faithfully. Forcing all 30 sweeps with `e_conv = 0` changes nothing, so an early
stop inside the noisy phase is not it either.

So the caution belongs on `noise` alone: that cold run goes from +3.4e-03 (`<S²>` = 0) to
+2.9e-02 (`<S²>` = 6) when a schedule is switched on, and stays there through 22 clean sweeps.
Block2 at the same bond dimension, forced to `SymmetryTypes.SZ` so it has the same freedom to
leave the singlet, does not — same schedule, `<S²>` = 0, slightly improved. The two engines
agree to 3e-04 on this cell without noise. `examples/compop/restart_trap_sweep.py` reruns the
comparison (`NOISE=1e-3,1e-3,...`) and reports the trial's own on-H energy as its own column, so
a trapped precondition cannot be misread as a restart effect again.

Note also that `<S²>` is **not** a universal detector even though it is the best one
available: it catches the septet traps above, but the OH trap sits at the correct
`<S²>` = 0.75 throughout.

The interactive counterpart is
[examples/compop/convergence_ladder.py](../../examples/compop/convergence_ladder.py) — run a
bond-dimension ladder, get the verdict and the dw-extrapolation, and diff two runs with
`--json` / `--baseline` to tell whether an escaping method actually escapes.

**Three more files close holes where a defect would be silent rather than loud:**

* **The `approx_kernel` schedule**
  ([test_approx_schedule.py](../../tests/test_approx_schedule.py)). `test_contract.py`
  proves `approx_kernel` exists and binds; nothing proved it was *cheaper*. A solver whose
  `approx_kernel` quietly ran the full schedule passes every existing test and every energy
  assertion — it is just slower, in the inner loop of every CASSCF. A stub `_core`
  records the exact `compute(...)` each entry point issues (the only way to observe `e_conv`,
  which is not stored anywhere), and a real solve at `max_bond = 24` confirms fewer sweeps is
  less work. It also pins the `tol` arithmetic, which reads backwards: pyscf passes
  `tol = max(conv_tol, norm_gorb**2 * .1)`, *large* early, and `max(approx_e_conv, tol)` means
  a large early `tol` **loosens** the solve while a small late one is ignored. `approx_e_conv`
  is a floor, never a ceiling. `UCASSCF` passes no `tol` at all, so that refinement never
  fires on the unrestricted path.
* **OOC under real pressure** ([test_ooc_at_scale.py](../../tests/test_ooc_at_scale.py)).
  `test_engine_gates.py` gates `ooc=1` for bit-identity on six orbitals at `max_bond = 16`,
  where the operators fit in a few MB and the pager can be correct by doing almost nothing.
  This runs CAS(10,10) at `max_bond = 256`, which writes ~95 MiB across ~70 files, and
  asserts the same bit-identity (`==` on the energy and `dw`, exactly 0 on the RDMs) *plus*
  that the paging happened at all — the byte count is asserted, not assumed, because
  otherwise every check is satisfied by an `ooc` flag that was accepted and ignored. It also
  gates that `cleanup()` removes the scratch tree, which nothing else would notice.
* **Unrestricted active-space edges** (`UnrestrictedActiveSpaceEdges` in
  [test_unrestricted_dmrgci_O2.py](../../tests/test_unrestricted_dmrgci_O2.py)).
  `ncore_a != ncore_b` — which pyscf allows and gates upstream, and which makes the two
  `h1eff` blocks differ by far more than the UHF orbitals alone (`max|ha - hb| = 1.5` on OH)
  — plus zero-core and zero-virtual (`ncas == nao`) on both the restricted and unrestricted
  paths. All match pyscf to 1e-15. Note the `(ncore, nelecas)` pair must be chosen together:
  pyscf asserts, with an empty message, on any inconsistent combination.

**Is the GPU actually being used?** `TheGpuPathIsActuallyTaken` in
[test_engine_gates.py](../../tests/test_engine_gates.py) is the only gate that answers
this, and it exists because the demotion is silent by construction: the engine computes
`use_gpu = opts.gpu && gpu_available()`, so a build without CUDA, a broken driver or a
stray `CUDA_VISIBLE_DEVICES=` gives *correct* energies on the CPU block-sparse executor with
no warning — that executor is both the deliberate fallback and the correctness oracle, so
nothing downstream looks wrong. Only the wall clock changes. Note that `requires_engine`
establishes a device *exists*, not that the engine used it.

The gate runs one solve per arm in a **fresh subprocess**, because `gpu_vram_peak_mib()` is a
process-wide high-water mark and an in-process check would already be non-zero from an
earlier test. Measured:

| arm | wall clock | `gpu_vram_peak_mib()` | `gpu_pool_peak_mib()` |
|---|---|---|---|
| shipped (`gpu = True`) | **15.1 s** | 761.8 | 414.9 |
| forced `gpu = False` | 56.8 s | **0.0** | **0.0** |

on N2/cc-pVDZ CAS(10,10) at `max_bond = 200` — a **3.8×** difference that would otherwise
read as "the box is busy today". `nvidia-smi --query-compute-apps` independently confirms the
process holding device memory. The two paths agree on the energy to 1.4e-14, inside the
`< 1e-10` GPU-vs-CPU tolerance the layered-oracle discipline specifies.

`gpu` is deliberately **not** a constructor keyword — it is hardcoded `self.gpu = True` and
passed explicitly to the engine rather than left to `COMPOP_GPU`, which several session
code paths ignore. There is no `gpu` key in the `tuning` table either, so the only way to
reach the CPU executor is to assign the attribute by hand, which is what the control arm of
that gate does and the one legitimate use.

Run `tests/test_contract.py` first when something breaks: it is the fast one, it cannot be masked
by a build failure, and it is what catches the *invisible* regression — adding a
`contract_2e` or `large_ci` reroutes PySCF into dense CI algebra without failing any test
that computes an energy.

### Bond-dimension ladders

A projected ladder is **not** simply a cheaper substitute for independent runs, in either
direction: ramping up carries a trap on stretched N2/cc-pVDZ CAS(10,10) (32 → … → 256 ends
77 mHa above a cold M=256 run, at `dw = 0`) and *escapes* one on stretched N2/STO-3G CAS(6,6),
where a cold M=64 run lands in a septet 5.4e-02 high while the projected ladder reaches exact
CI. Both are gated in
[test_project_ladder.py](../../tests/test_project_ladder.py). Compare the two before
trusting either — [examples/compop/convergence_ladder.py](../../examples/compop/convergence_ladder.py)
does exactly that as its `cold` and `ramp` strategies.

### Entropies and mutual information

**The entropies and the mutual information describe whatever state the sweep retained.** All three
are built from the same measurement pass as the RDMs, and they have *no self-check of their
own*. Historically that mattered a great deal: while the retained-state defect was open
(fixed 2026-08-05, `docs/python/README.md` §8), BeH2 CAS(4,4) gave `S1 = [0.0248, 0.0008, 0.0139, 0.0139]` with max
MI 0.0123 on a good run and `[0.0136, 0.6931, 0.9164, 0.3446]` with max MI 0.6382 on a bad
one — a **52× inflated** entanglement picture, with every structural bound (non-negativity,
MI diagonal zero, MI symmetry, `S1 ≤ ln 4`, `S1s ≤ ln 2`) satisfied in *both* cases. None of
those bounds is a detector; the energy-reconstruction invariant is (`docs/python/README.md` §8).

Two things worth keeping from that episode, now that it is fixed. `0.693147 = ln 2` exactly,
an occupation pinned at ½, is the fingerprint of a scrambled state rather than a physical
result. And the one cross-check that *does* have teeth is gated in the suite: for a
number-conserving state the one-spin-orbital density matrix is `diag(1−n, n)`, so
`spin_orbital_entropy()` must equal the binary entropy of the `make_rdm1s` diagonal — it
matches to 1e-16, which is how we know the entropy code itself was faithful all along and was
merely reporting the state it was given.
