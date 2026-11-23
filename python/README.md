# Installing `gpu_dmrg_scf` — the PySCF DMRGCI / DMRGSCF interface

`gpu_dmrg_scf` lets stock `mcscf.CASCI` / `CASSCF` / `UCASCI` / `UCASSCF` use the `compop`
GPU DMRG engine as their FCI solver, the way [pyscf/dmrgscf][dmrgscf] swaps in
Block/StackBlock. It is pure Python — [gpu_dmrg/pyscf/](gpu_dmrg/pyscf) is the interface, with
the rest of the `gpu_dmrg` package beside it (listed in [§2](#2-install-the-interface)); the
compute lives in the `_compop` C++/CUDA extension built by CMake.

So installation is two separate things:

| | what | how |
|---|---|---|
| 1 | the **extension** `_compop` | built by CMake, never pip-installed (it is a build artifact) |
| 2 | the **interface** `gpu_dmrg_scf` | `pip install -e python/` |

Step 2 is optional but recommended: without it you must put `python/` on `PYTHONPATH`
(or `sys.path`) in every script.

> **Looking for the user-facing documentation?** The rendered
> **[PySCF interface](../docs/content/docs/pyscf.mdx)** chapter of the docs site is the narrative reference —
> the `fcisolver` contract, the solver parameters, what stock PySCF gives you, the multi-rank
> rules, the scope table and the validation summary. *This* file is the install guide and the
> operational deep dive: build recipes, the test-suite map, and the troubleshooting entries
> (§8) that go one level below the site.

[dmrgscf]: https://github.com/pyscf/dmrgscf

---

## 0. Prerequisites

- **A CUDA GPU.** The engine is GPU-only by design — there is no CPU-DMRG fallback, and
  the unmaintained CPU path gives *different* (worse-converged) energies, so it is not
  offered as one.
- Python ≥ 3.10, plus `numpy` and `pyscf` ≥ 2.5 (pulled in by step 2).
- The build dependencies of the engine itself: OpenBLAS, MPI (C API — a hard dependency
  even for serial runs), OpenMP, CUDA, nanobind. See the top-level
  [README.md](../README.md).

## 1. Build the extension

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DDMRG_CUDA_ARCH=native \
      -DPython_EXECUTABLE=$PWD/.venv/bin/python
cmake --build build --target _compop -j8
```

- `--target _compop` builds just the Python module and skips the C++ test binaries.
- `DMRG_CUDA_ARCH` defaults to `native`. Set it explicitly to cross-compile or when
  `native` misdetects: `86` (RTX 3090), `80` (A100), `90` (H100).
- **`Python_EXECUTABLE` must point at the interpreter you will run with**, or configure
  fails at `python -m nanobind --cmake_dir`.
- If `nvcc` rejects your default compiler (CUDA 12.0 refuses GCC > 12, and many distros
  default to 13+), pin **both** the C++ and the nvcc host pass so one libstdc++ is used
  across the tree:

  ```bash
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12
  ```

Success looks like `build/_compop.cpython-3XX-<platform>.so`.

## 2. Install the interface

```bash
.venv/bin/pip install -e python/
```

If the venv has no `pip` — one created by `uv venv` does not — use `uv` instead:

```bash
VIRTUAL_ENV=$PWD/.venv uv pip install -e python/
```

`python/[gpu]` instead adds cupy, which `Mps.dets(device="gpu")` needs; the engine does not.

**Editable (`-e`) on purpose.** The package is developed in-tree, so an editable install
keeps `__file__` pointing at `python/gpu_dmrg/`: edits take effect with no
reinstall, *and* the relative lookup in step 3 keeps working.

**One package, one module per concern.** The split rule is that code goes in `gpu_dmrg.pyscf`
only if it touches a PySCF API *and* is part of the fcisolver surface; everything else has its
own module, so the interface package is the interface and nothing else.

| module | holds | imports pyscf? |
|---|---|---|
| `gpu_dmrg.pyscf.fcisolver` | `DMRGCI`, the integral normalizers, the default scratch root | yes |
| `gpu_dmrg.pyscf.shortcuts` | `DMRGSCF`/`DMRGCASCI` | yes |
| `gpu_dmrg.pyscf.sync` | `sync_orbitals` and the CAS-object hooks that keep every rank on rank 0's orbitals | yes |
| `gpu_dmrg.pyscf.spin` | `spin_square` of the whole CAS wavefunction | yes |
| `gpu_dmrg.pyscf.guess` | the internal (U)CISD and the `ci_guess` form adapter | yes |
| `gpu_dmrg.analysis` | `analyze_convergence`, `rdm_energy_residual` | yes |
| `gpu_dmrg.fcidump` | writing an active space out for an external SCI solver | yes |
| `gpu_dmrg.launch` | the launcher and the communicator a run uses | no |
| `gpu_dmrg.reorder` | orbital-order algebra for analysis (`ordering_cost`, `reorder_integrals`, `invert_order`); the engine chooses and applies the order | no |
| `gpu_dmrg._engine` | finding and importing the built extension | no |
| `gpu_dmrg.state.ci` | CI wavefunction → right-canonical isometries | no |
| `gpu_dmrg.state.io` | the block-sparse MPS file — save/load | no |
| `gpu_dmrg.state.mps` | the `Mps` object over the tensors and the QN tables | no |
| `gpu_dmrg.state.dets` | a converged MPS read back out as its leading determinants | no |
| `gpu_dmrg.state.quimb` | the MPS as a quimb network of symmray arrays, and back | no |

`gpu_dmrg` re-exports the fcisolver surface, so `from gpu_dmrg import DMRGCI, spin_square`
resolves. It also forwards `Dmrg` and the engine's module functions to the extension, which it
loads on first use (`from gpu_dmrg import Dmrg`). Further, `gpu_dmrg.pyscf`, `gpu_dmrg.analysis` and `gpu_dmrg.state` (`Mps`) re-export their
public names. `gpu_dmrg.scf` is an alias that re-exports `gpu_dmrg.pyscf` with the helpers it
uses, public and private, so `from gpu_dmrg.scf import launcher_size, spin_square,
analyze_convergence` resolves too. `launch`, `reorder`, `_engine` and the `state` modules import
neither `pyscf` nor `_compop` at module scope.

`gpu_dmrg_scf` stays as a top-level shim: it rebinds `sys.modules` to `gpu_dmrg.scf`, so
`import gpu_dmrg_scf` hands back that same module object and every existing import and
attribute keeps working. `mock.patch.object` replaces a name only where it is looked up: to
swap the extension the solver loads, patch `gpu_dmrg.pyscf.fcisolver._import_compop`, not the
alias. It is the only top-level name installed — before the
package, all six went in flat and claimed `utils`, `ci_guess`, `ci_to_mps` and `dmrg_analysis`
in whatever environment they landed in.

A module with a `__main__` demo runs with `-m`, since the imports inside the package are
relative:

```bash
PYTHONPATH=$PWD/python python -m gpu_dmrg.state.ci
```

`unrestricted_FCIDUMP` is the outbound half of the starting-guess path: it writes an active
space to an FCIDUMP file for an external SCI solver, whose wavefunction then starts the
sweep. Same active space the solver itself consumes — the `(h1e_a, h1e_b)`
and `(eri_aa, eri_ab, eri_bb)` that `UCASCI.get_h1eff()`/`get_h2eff()` return, no reshaping in
between.

```python
from gpu_dmrg.fcidump import unrestricted_FCIDUMP

mc = mcscf.UCASCI(mf, ncas, nelecas)
h1, ecore = mc.get_h1eff()
unrestricted_FCIDUMP(h1, mc.get_h2eff(), nelecas, 'active.FCIDUMP', h0=ecore)
```

It is a separate module rather than part of `gpu_dmrg_scf` because it shares nothing with the
fcisolver — no engine import, no session, no MPI — and because the format it writes is **SBD's**,
not one this engine reads: spin-orbital labels alternate spin every index (1,2 = orbital 0
alpha/beta), which is *not* the contiguous alpha-block-then-beta-block convention Qiskit and most
other writers emit. Getting that wrong yields a perfectly well-formed file that the consumer reads
happily and answers wrongly, so it is round-trip gated by
[tests/python/test_unrestricted_fcidump.py](../tests/python/test_unrestricted_fcidump.py) against a
parser that places values by permutational symmetry rather than replaying the writer's loops.

## 3. How `_compop` is located

The interface imports the extension lazily, on the first `kernel()` call, searching in
this order:

1. an ordinary `import _compop` — i.e. already on `PYTHONPATH`;
2. the `DMRGCI.module_path` attribute;
3. the `COMPOP_MODULEPATH` environment variable;
4. **`<repo>/build`**, resolved relative to `python/gpu_dmrg/_engine.py`.

Step 4 is why a plain checkout needs no environment variables at all. Use `COMPOP_MODULEPATH`
when the build tree lives somewhere else (a container image, a shared scratch build).

## 4. Verify

```bash
python -c "
import gpu_dmrg_scf as G
print('interface:', G.__file__)
print('extension:', G._import_compop().__file__)
print('version:  ', G._import_compop().version())
"
```

Then run the smallest end-to-end example — O2 triplet CAS(6,8) against pyscf's own CASCI:

```bash
OMP_NUM_THREADS=4 python -u examples/python/simple_casci.py
```

```
Reference CASCI energy: -149.670911036911
GPU DMRGCI energy:      -149.670911036911
Energy difference:      0.00e+00
<S^2> (measured, SZ engine): 2.000000
```

`OMP_NUM_THREADS` is worth capping on a many-core box: unset, OpenMP takes every core and
tiny active spaces thrash on busy-wait barriers.

### Run the test suite

```bash
ctest --test-dir build -R "pyscf_contract|pyscf_dmrgci" --output-on-failure   # or, directly:
OMP_NUM_THREADS=4 python -m pytest -q tests/python/
```

Expect one `xfailed` and no failures — occasionally with one or two *skips* from
`test_convergence_analysis.py`, whose trap cells are only deterministic single-threaded: the
last-bit integral drift of #6 can move the fixed point those tests are about, so they skip with
a reason rather than assert flakily. The two invocations above are no longer expected to agree
case-for-case: ctest now runs one process per file at `OMP_NUM_THREADS=1`, while the direct
`pytest tests/python/` run puts every file in one process — where `test_noise_escape.py`'s
module-level `lib.num_threads(1)` happens to pin pyscf for everything collected after it, and
`MKL_NUM_THREADS` is left alone. The three `xfail`s that
used to live in `test_rdm1s.py`
were a **retained-state engine defect**, fixed 2026-08-05. Those four atoms are the regression
gate. The one remaining `xfail` is deliberate and open: it is `KnownTrap` in
`test_truncated_convergence.py`, which pins issue #5 in the noise-free configuration it was
measured in — `noise` escapes it (see below), the xfail records what happens without one. Cases that drive the engine skip themselves cleanly when no CUDA device is
present, so the suite stays green on a GPU-less machine.

Two families of ctest gate, split by what they need:

| gate | needs | what it covers |
|---|---|---|
| `pyscf_contract` | nothing — no GPU, **no built extension** | the fcisolver contract: required members, forbidden ones absent, every upstream call shape binds, the guards, both integral conventions |
| `pyscf_dmrgci_*` | the extension; a GPU for most cases | one gate per file in `tests/python/`, covering everything that actually solves — RDM conventions, N2 CAS(4,4) vs dmrgscf's published reference, the engine gates, the truncated regime, and the stock-PySCF driver surfaces end to end |

`ctest -R pyscf_dmrgci` selects the whole family; `-R pyscf_dmrgci_rdm1s` selects one file. The
gates are generated by `file(GLOB … CONFIGURE_DEPENDS tests/python/test_*.py)`, so a new test file
still needs **no CMake edit** — CMake re-runs configure by itself and the new gate appears. Each
runs at `OMP_NUM_THREADS=1` (the files whose cells sit near basin boundaries need the #6 integral
drift pinned out); `test_engine_gates.py` is the deliberate exception at 4, since one of its cases
*is* the sentinel watching for that drift.

Splitting them was issue #20: as a single directory-wide invocation this was 519 s of a 769 s
suite and printed nothing for 8.6 minutes, which reads as a hang.

**Driver surfaces** ([tests/python/test_mcscf_drivers.py](../tests/python/test_mcscf_drivers.py))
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
* **DMRG-CASSCF needs a well-behaved orbital surface.** There is no MPS restart, so every
  macroiteration is a fresh DMRG run and the CI update is not perfectly smooth. On
  N2/STO-3G CAS(4,4) the optimizer was still 4.7e-03 above PySCF with `|grad| = 1.7e-03`
  after 12 macroiterations; on N2/cc-pVDZ CAS(4,4) plain, DF and frozen CASSCF all converge
  to within 1.4e-09 with `|grad| ~ 3e-06`. Pick the reference accordingly before concluding
  anything from a CASSCF comparison.

**The multi-state boundary**
([tests/python/test_multistate_boundary.py](../tests/python/test_multistate_boundary.py))
gates the ways PySCF can ask for more than one solve covers, each of which would fail
*silently* rather than loudly. `state_average_mix_()` with one root per solver must keep
working and stay exact; `fix_spin_()` must raise (see §7 and §8); a symmetry request must warn
exactly once per run and still give the right energy. Several roots of one sector
(`nroots`, `state_average_()`) are [tests/python/test_state_average.py](../tests/python/test_state_average.py)'s.
Two notes from building it:

* The symmetry warning lands on the **driver's** stdout at the **driver's** verbosity, not
  the solver's — `CASCI` passes its own Logger as the `verbose` kwarg and
  `logger.new_logger` returns a Logger argument unchanged. Setting `fcisolver.verbose = 4`
  under a quiet `mc` shows you nothing.
* That file uses `symmetry='D2h'` rather than the natural Dooh on purpose. Under Dooh this
  CAS(4,4) takes half of a 2D irrep and pyscf's own symmetry-adapted FCI refuses it
  (`PointGroupSymmetryError: Incomplete 2D-irrep orbitals`). Our solver proceeds, since
  ignoring irreps is what it does — leaving nothing to compare against.

**Engine gates** ([tests/python/test_engine_gates.py](../tests/python/test_engine_gates.py))
are worth calling out, because `test_contract.py` only proves the gate kwargs are *accepted*
— a signature check passes just as well if `_engine_kwargs()` drops one on the floor. That
file sets each gate, runs a real solve, and holds it to what the gate promises: `ooc`,
`ab_offload`, `form_resident`, `no_compshell` and a 1-rank `comm` must be **bit-identical**
to the default (`==` on the energy, exact 0 on the RDMs); `dav_rtol` must move the result by
the documented amount. Chunk budgets (`gpu_chunk_doubles`, `plan_batch`) are deliberately gated only on
  correctness, never bit-identity — different chunk boundaries are allowed to change FP
  summation order.

**The truncated regime**
([tests/python/test_truncated_convergence.py](../tests/python/test_truncated_convergence.py))
is the newest file and closes the suite's largest blind spot. Every *other* physics gate pins
`max_bond` at `4**(ncas//2)` or above, where the MPS spans the full CI space: `dw` is 0, the
energy is exact, and two sweeps converge it. In that regime DMRG is an expensive exact
diagonalization, so nothing that only breaks under approximation can be seen — and three
defects were living there at once: issue #5, the sweep-cap defaults (§8), and the dw-aware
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
mc.fcisolver.noise = [1e-3]*4 + [1e-4]*2 + [1e-5]*2    # sweep s at noise[s]; the rest clean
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
[examples/compop/convergence_ladder.py](../examples/compop/convergence_ladder.py) — run a
bond-dimension ladder, get the verdict and the dw-extrapolation, and diff two runs with
`--json` / `--baseline` to tell whether an escaping method actually escapes.

**Three more files close holes where a defect would be silent rather than loud:**

* **The `approx_kernel` schedule**
  ([test_approx_schedule.py](../tests/python/test_approx_schedule.py)). `test_contract.py`
  proves `approx_kernel` exists and binds; nothing proved it was *cheaper*. A solver whose
  `approx_kernel` quietly ran the full schedule passes every existing test and every energy
  assertion — it is just slower, in the inner loop of every CASSCF. A stub `_compop`
  records the exact `compute(...)` each entry point issues (the only way to observe `e_conv`,
  which is not stored anywhere), and a real solve at `max_bond = 24` confirms fewer sweeps is
  less work. It also pins the `tol` arithmetic, which reads backwards: pyscf passes
  `tol = max(conv_tol, norm_gorb**2 * .1)`, *large* early, and `max(approx_e_conv, tol)` means
  a large early `tol` **loosens** the solve while a small late one is ignored. `approx_e_conv`
  is a floor, never a ceiling. `UCASSCF` passes no `tol` at all, so that refinement never
  fires on the unrestricted path.
* **OOC under real pressure** ([test_ooc_at_scale.py](../tests/python/test_ooc_at_scale.py)).
  `test_engine_gates.py` gates `ooc=1` for bit-identity on six orbitals at `max_bond = 16`,
  where the operators fit in a few MB and the pager can be correct by doing almost nothing.
  This runs CAS(10,10) at `max_bond = 256`, which writes ~95 MiB across ~70 files, and
  asserts the same bit-identity (`==` on the energy and `dw`, exactly 0 on the RDMs) *plus*
  that the paging happened at all — the byte count is asserted, not assumed, because
  otherwise every check is satisfied by an `ooc` flag that was accepted and ignored. It also
  gates that `cleanup()` removes the scratch tree, which nothing else would notice.
* **Unrestricted active-space edges** (`UnrestrictedActiveSpaceEdges` in
  [test_unrestricted_dmrgci_O2.py](../tests/python/test_unrestricted_dmrgci_O2.py)).
  `ncore_a != ncore_b` — which pyscf allows and gates upstream, and which makes the two
  `h1eff` blocks differ by far more than the UHF orbitals alone (`max|ha - hb| = 1.5` on OH)
  — plus zero-core and zero-virtual (`ncas == nao`) on both the restricted and unrestricted
  paths. All match pyscf to 1e-15. Note the `(ncore, nelecas)` pair must be chosen together:
  pyscf asserts, with an empty message, on any inconsistent combination.

**Is the GPU actually being used?** `TheGpuPathIsActuallyTaken` in
[test_engine_gates.py](../tests/python/test_engine_gates.py) is the only gate that answers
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

Run `pyscf_contract` first when something breaks: it is the fast one, it cannot be masked
by a build failure, and it is what catches the *invisible* regression — adding a
`contract_2e` or `large_ci` reroutes PySCF into dense CI algebra without failing any test
that computes an energy.

## 5. Without installing

Both work; the install just spares you from repeating them.

```bash
# add python/ to the path for one command
OMP_NUM_THREADS=4 PYTHONPATH=build:python python -u examples/python/simple_casci.py
```

```python
# or self-locate inside the script, as examples/python/dmrgscf_h8.py does
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'python'))
```

Note that an `__init__.py` does **not** help here: it makes a directory a package, but the
directory still has to be on `sys.path` — you would then need the repo *root* on the path
and would import `python.gpu_dmrg_scf`, which is worse.

## 6. Using it

```python
from pyscf import gto, scf, mcscf
from gpu_dmrg_scf import DMRGCI, DMRGSCF, DMRGCASCI

mf = scf.RHF(mol).run()

# (a) dmrgscf-native: plain pyscf objects, solver swapped
mc = mcscf.CASCI(mf, 8, 8)
mc.fcisolver = DMRGCI(mol, max_bond=1000, e_conv=1e-7)
mc.kernel()

# (b) shortcuts — these build the mcscf object AND install the solver
mc = DMRGCASCI(mf, 8, 8, max_bond=1000).run()    # CASCI  + DMRG
mc = DMRGSCF(mf, 8, 8, max_bond=1000).run()      # CASSCF + DMRG

# unrestricted: same solver class, it dispatches on the tuple integrals
umf = scf.UHF(mol).run()
mc = mcscf.UCASSCF(umf, 8, (5, 3))
mc.fcisolver = DMRGCI(mol, max_bond=1000)
mc.kernel()
```

`DMRGCI` is the **solver**; `DMRGCASCI` / `DMRGSCF` are the **shortcuts**. The naming
follows dmrgscf, where `DMRGCI` is likewise the class.

### Beyond the fcisolver contract

PySCF never calls these — they are the engine's own observables, forwarded so you do not
have to reach past `mc.fcisolver` for them. All take no arguments (no `(state, norb, nelec)`,
unlike the RDM family) and use the engine's types and conventions, documented in
[docs/content/docs/api.mdx](../docs/content/docs/api.mdx):

```python
sol = mc.fcisolver
sol.discarded_weight()                      # dw of the last run; 0 means the MPS is exact
sol.sweeps_done(), sol.converged
sol.spin_square(mc.ci, mc.ncas, mc.nelecas) # ACTIVE space only — see §8 for the total
sol.orbital_entropy()                       # norb single-orbital entropies (nats), <= ln 4
sol.spin_orbital_entropy()                  # 2*norb, index i*2+s, s = 0 is alpha, <= ln 2
sol.mutual_information()                    # norb x norb, I_pq = ½(S1_p + S1_q − S2_pq)
sol.mutual_information(spin_orbital=True)   # 2*norb x 2*norb
```

### Orbital reordering

DMRG represents a 1D chain, so entangled orbitals placed far apart cost bond dimension. The
exact CI energy is invariant under an orbital permutation, so any gain at fixed `max_bond` is
free. The engine chooses the order, permutes the integrals into it and returns every result in
your orbital order; `DMRGCI` forwards the setting:

```python
sol.reorder = 'fiedler'       # order from the exchange integrals |(pq|qp)|. Free.
sol.reorder = 'fiedler-mi'    # order from the MI of a probe solve. One extra small DMRG.
sol.reorder_bond = 32         # that probe's M; default max(16, max_bond // 8)
sol.reorder = [2, 0, 3, 1]    # an explicit order: site k holds orbital order[k]
sol._order                    # the order the last run used
```

`'off'` is the default and is bit-identical to the solver without the feature. Restricted,
unrestricted and `sym='su2'` (except `'fiedler-mi'`, whose probe needs the two-orbital mutual
information). `kernel()` chooses the order, `approx_kernel()` reuses it. The engine-level
interface is `Dmrg(reorder=...)` and `Dmrg.order()` ([docs/content/docs/api.mdx](../docs/content/docs/api.mdx)).

On stretched N₂/6-31G CAS(10e,8o) at `max_bond = 24`, the two modes reach −108.6748 and
−108.8175 against −108.6406 canonical and −108.8205 exact.

Every RDM and entropy comes back in **your** orbital order, so this is a drop-in change;
`ab_ovlp` is given in your order too. See
[docs/content/docs/pyscf.mdx](../docs/content/docs/pyscf.mdx) for the trade between the two sources, and
`examples/compop/reorder_vs_block2.py` for the Block2 cross-check.

### MPS restart across macroiterations

By default every solver call is a fresh DMRG run — full warm-up, full sweep schedule. Reuse the
previous call's MPS as the warm-up seed instead:

```python
mc.fcisolver.mps_restart = True
```

Only the **isometries** carry over. The renormalized operator blocks cannot: they were
built against the previous macroiteration's orbitals, so the engine rebuilds them from the
rotated integrals and takes the isometries as given. That rebuild also skips the dense per-site
eigensolve that dominates a cold warm-up, so it is cheaper than the warm-up it replaces.

On N₂/cc-pVDZ CAS(10,10) at 1.6 Å, `max_bond = 64`, 8 macroiterations: **462 s → 217 s (2.1×)**.

It is **off by default because on a hard cell the trial costs accuracy.** A trial decides which
basin a noiseless sweep settles into (issue #5), so it changes *where* a run converges, not just
how fast it gets there. `examples/compop/restart_trap_sweep.py` measures that directly — converge
on `H`, rotate the orbitals, solve `H'` cold and from a trial, compare both to the rotation-invariant
exact energy. Over ten cells including every documented trap: 6 identical, 1 trapped identically
either way (stretched N₂/STO-3G at +5.4e-02, ⟨S²⟩ = 12 — a septet), and **3 where the trial run
converged higher**, by +1.5e-04 to +2.1e-04. All three are N₂/cc-pVDZ CAS(10,10), same sign every
time, and the bias survives to M = 96. Zero escapes.

A systematic 2e-04 feeding a CASSCF orbital gradient is a poor trade for wall time, and the cells
where it bites are the large stretched active spaces production runs look like. Note also that a
full-CASSCF timing comparison does *not* settle this: it confounds the DMRG solve with the orbital
trajectory, and on this very cell it reports the trial run 5.2e-04 *lower* while the controlled
probe reports it higher.

The solver refuses a restart automatically when it would be meaningless: different active space,
different spin sector, or a changed orbital order. That last case is the dangerous one —
site `i` holds orbital `order[i]`, so a re-derived permutation makes every retained isometry
describe a different orbital *with the dimensions still lining up*, which nothing downstream
would catch.

Runnable: [`examples/python/mps_restart.py`](../examples/python/mps_restart.py) for the in-process
restart (the engine call, then the same DMRGSCF with and without the flag), and
[`examples/python/mps_export_trial.py`](../examples/python/mps_export_trial.py) for taking the
isometries *out* of the session — `export_isometries()` to a file and `trial_mps()` back on a
fresh one. That file is the block-sparse format under [Storing an MPS](#storing-an-mps).

### CI starting guess

`mps_restart` needs a previous run to reuse; `ci_guess` covers the first one, starting the sweeps
from a CI wavefunction instead of from the warm-up's own block-Hamiltonian eigenvectors.

```python
mc.fcisolver.ci_guess = 'cisd'        # (U)CISD on the active space, run internally
```

Five forms, all funnelling through one interchange format — the determinant list:

| `ci_guess` | source |
|---|---|
| `'cisd'` | (U)CISD on the active-space Hamiltonian, internal; nothing needed from the caller |
| `[((alpha_str, beta_str), coeff), ...]` | an external selected-CI solver (Dice/Arrow), or a hand-built guess |
| `(occ, coeff)` | the same list as an `(ndet, ncas)` uint8 occupation array of `0/1/2/3` |
| dense CI vector | a CASCI/FCI vector, or a PySCF `SCIvector` |
| `Mps` | `Mps.load(path)`, `solver.export_state()`, or `Mps.from_isometries(drv.export_isometries(), norb)` |

A raw isometry chain (a state dict) raises, pointing at `Mps.from_isometries`. It need not
record the orbital order it was built under, so one from a `reorder`ed run describes a different
orbital at every site with the dimensions still lining up; `mps.order` carries it, and the solver
warns only when it disagrees with the run's.

The two determinant encodings are the same wavefunction and differ only in reach: the bit-string
form tops out at 64 orbitals — 63 through PySCF, whose `cistring.addrs2str` refuses `norb >= 64`
and whose `make_strings` returns occupation *lists* above it — and warns past that; the
occupation array has no width limit.

PySCF's `ci0` takes the same forms and overrides the attribute for one call; anything else is
**ignored**, because CASSCF hands `mc.ci` back as `ci0` and for this solver that is an opaque
token. With `reorder` active the guess is permuted into site order automatically, fermionic
sign included.

Three knobs shape the trial:

| attribute | default | meaning |
|---|---|---|
| `ci_guess_bond` | `max_bond` | the trial run's **warm-up dimension** — the trial-start path adopts each isometry verbatim, so their bond dimensions replace `warmup_bond`, which does not apply. Hard cap, clamped to `max_bond` |
| `ci_guess_tol` | `1e-8` | threshold: keep determinants with \|c\| above it. Cuts derived determinants (CISD, CI vector); a list passed in directly is kept whole |
| `ci_guess_max_dets` | `None` | budget: keep at most this many, largest \|c\| first. Cuts every source |

`ci_guess_bond` defaults to `max_bond` rather than `warmup_bond` because `warmup_bond` bounds a
dense per-site eigensolve the trial-start path never performs; capping the trial for it costs
+1.8e-04 and six extra sweeps on H₂O/6-31g CAS(8,8) and saves nothing.

Fidelity lost by dropping determinants is exactly half the coefficient weight dropped, and is
*not* absorbed by the bond-dimension truncation — but it saturates fast. On C₂H₄/cc-pVDZ CISD the
top 5000 of 20543 determinants carry 99.69 % of the weight, costing 1.5e-3 against the 2.1e-2 the
state's own M = 50 truncation already costs.

Measured against the exact CASCI of the same space, `warmup_bond` set on both sides:

| cell | M | reorder | cold | `'cisd'` | sweeps |
|---|---|---|---|---|---|
| LiH/STO-3G CAS(4,6) | 8 | off | +1.66e-01 | **+9.40e-06** | 5 → 2 |
| N₂/6-31g CAS(10,8) 1.6 Å | 24 | off | +1.89e-02 | +1.20e-02 | 12 → 6 |
| N₂/6-31g CAS(10,8) 2.4 Å | 24 | fiedler | +4.02e-06 | +3.41e-06 | 5 → 3 |
| H₂O/6-31g CAS(8,8) | 16 | off | +1.48e-03 | +1.13e-03 | 12 → 6 |

Under a full CASSCF the trial fires on every macro- and micro-iteration, and it pays: N₂/6-31g
CAS(10,8) at M = 64 reaches the **same converged energy to 12 digits** in **51.5 s against
167.2 s** (3.2×), because every solve in the sequence converges in fewer sweeps.

**Off by default**, on the same reasoning as `mps_restart`: the LiH row is a cold run *trapping*
1.7e-01 above the exact answer while the trial starts in a different basin, so this changes
results and not only timings. It is only consulted on the branch that would otherwise start
cold, so it never competes with a retained MPS.

Runnable: [`examples/python/ci_guess_cisd.py`](../examples/python/ci_guess_cisd.py) walks the
whole path on N₂/STO-3G — the determinants, the check that the MPS built from them *is* the CISD
wavefunction (same energy to 1e-13), the trial engine call, and both ways of handing the guess
in: `'cisd'` computed internally, and a determinant list written to a file and passed back.

### CI wavefunction → MPS

`gpu_dmrg.state.ci` is the whole path from a CI wavefunction to a starting guess the engine accepts. The
decomposition follows Li 2021 ([Electron. Struct. **3** 014001](https://doi.org/10.1088/2516-1075/abe192))
§2.2: bipartition at each bond, SVD the coefficient matrix per `(N, 2Sz)` sector, and keep the
*right* renormalized states — the paper's right-canonical form, eq. 11.

Its interchange format is a determinant list. Everything funnels through it, so an internally
computed CISD, a Dice/Arrow output and a hand-built guess share every line of code below that
point — and therefore every test.

```python
from gpu_dmrg.state.ci import as_dets, cisd_dets, ci_to_dets, dets_to_isometries

dets = cisd_dets(myci)                         # (U)CISD amplitudes, no dense FCI vector
dets = ci_to_dets(civec, norb, nelec)          # ... or a dense CI/CASCI vector, or an SCIvector
iso, disc = dets_to_isometries(dets, ncas, Dmax=64)            # ready for Dmrg.trial_mps
```

`as_dets` accepts **two encodings of that list** and normalizes them to one:

```python
[((alpha_str, beta_str), coeff), ...]   # bit strings — PySCF's format. Warns above 63 orbitals
(occ, coeff)                            # occ an (ndet, ncas) uint8 array of 0/1/2/3, any width
```

Both carry coefficients in PySCF's spin-grouped convention (all `a+` then all `b+`), and the
eq. 13 phase to occupation ordering is applied to either identically by `ci_encoding` — so they
are the *same wavefunction*, not two conventions. `reorder_dets` preserves whichever it was
handed. The width ceiling on the string form is PySCF's, not ours: `cistring.addrs2str` raises for
`norb >= 64` and `make_strings` returns occupation lists there, so there is no >63-orbital PySCF
CISD to encode; the occupation form exists for external sources.

`as_dets` is also where the two list-shortening cuts live — `min_coeff` (a threshold) and
`max_dets` (a budget); `dets_to_isometries` forwards both.

**Scale.** The conversion is linear in the determinant count and in `Dmax`: 1.39 M determinants
over 80 orbitals convert in 34 s (2.4 s of it `ci_encoding`), with a peak buffer of 3.4 GB at
`Dmax = 100`. That buffer, `(n_prefix, 4, Dmax)` with `n_prefix ≈ 0.8·ndet` at the middle bonds,
is `Θ(ndet · Dmax)` and is the real ceiling — about 24 GB at 10⁷ determinants and `Dmax = 100`,
ten times that at `Dmax = 1000`. Removing it needs a streaming variational fit rather than the
exact per-bond SVD, not a faster language.

**`cisd_dets` exists because the dense route does not scale.** `ci.cisd.to_fcivec` inflates the
O(N²V²) amplitude vector to the *full* FCI dimension purely so the nonzeros can be pulled back
out. On N2/6-31g — 18 orbitals, a small case — that intermediate is 7.7 GB and the extraction
takes 5 s to recover 2002 determinants, 2e-4 % of the array; on N2/cc-pVDZ it is 10 TB, so the
conversion is not slow but impossible. Reading the five address patterns `to_fcivec` writes into
gives the same 6364 determinants in 0.02 s, bit for bit. The signs come from pyscf's own
`tn_addrs_signs` rather than being re-derived.

**With `reorder` active, pass the permutation.** Determinants name *orbitals*; an MPS names
*sites*. `dets_to_isometries(..., order=order)` applies `reorder_dets` first, which carries the
fermionic sign — the parity of the permutation induced on each spin string. Dropping it leaves
every dimension right and every site describing the wrong orbital; on N2/STO-3G it moves the
energy by 1.6e-01 Ha.

The lower-level steps are still there if you want them: `ci_encoding` (occupation form + the
eq. 13 phase), `dets_to_mps`, `mps_env_isometries`. Note that `dets_to_mps` sits *below* the
phase — what it takes is `ci_encoding`'s output, not a caller's raw amplitudes.

```python
d, dv = ci_encoding(dets, ncas)
tensors, bond_qs, disc = dets_to_mps(d, dv, ncas, Dmax=64)
```

`tensors[i]` has shape `(D_i, 4, D_{i+1})` with local index `0/a/b/2`; `bond_qs[i]` lists the
`(N, 2Sz)` of bond `i` (the bond *left* of site `i`), so it has `ncas + 1` entries running from
`[qtot]` down to `[(0,0)]`; `disc` is the total discarded weight.

Right-canonical is the form that matters here, because that is what the engine's environment
stores and what `restart()` adopts. `mps_env_isometries(tensors, bond_qs)` returns sites 1..K−2 as
the isometry chain `Dmrg.trial_mps` takes — the engine's state dict in its dense layout, the site
tensors as they are and the label of every bond state — and the engine cuts the blocks out and
checks them. It needs no re-canonicalization step.

Four checkers come with it, and they are worth using: `mps_amplitude(tensors, occ)` contracts the
MPS down to one determinant's coefficient, `mps_canonical_error(tensors, side)` reports
`max |Σ_n T_n T_nᵀ − I|` per site, `mps_to_fcivec(tensors, norb, nelec)` contracts the whole
state back to a PySCF FCI-shaped array, and `mps_schmidt_weights(tensors)` gives the squared
Schmidt values per bond (assuming right-canonical form, which is what makes it cheap). All the
failure modes here are silent — a left-canonical MPS has correct shapes everywhere, and so does
one with the two env row indices transposed.

`right_canonicalize(tensors, bond_qs, from_site=None)` is the repair rather than a check: it
re-gauges an MPS into the form above by a sweep of per-sector SVDs, keeping V† and pushing Uσ
left. Its caller is the engine export below — a sweep half that ends going forward hands over a
left-canonical MPS, which is the same state in the wrong gauge.

**Check the energy, not just the amplitudes.** The eq. 13 sign convention is the one error the
other checkers cannot see: dropping it leaves the discarded weight, the amplitude reconstruction
and the right-canonicality *bit-for-bit identical* and moves ⟨Ψ|H|Ψ⟩ by ~1e-2 Ha. So round-trip
through `mps_to_fcivec` and contract with pyscf:

```python
from pyscf.fci import direct_spin1
back = mps_to_fcivec(tensors, norb, nelec)                       # undoes the eq. 13 phase
h2e  = direct_spin1.absorb_h1e(h1e, eri, norb, nelec, .5)
e    = back.ravel() @ direct_spin1.contract_2e(h2e, back, norb, nelec).ravel() + ecore
```

Untruncated that reproduces the source wavefunction's energy exactly (1.8e-15 on a LiH/STO-3G
CISD); truncated, it degrades in step with the discarded weight.

**Hand it to the engine** with `Dmrg.trial_mps(iso, max_bond, n_sweeps)`. It takes exactly what
`mps_env_isometries` returns, works on a *fresh* session (nothing needs to be retained first), and
rides the same trial-start path as `restart()`: the renormalized blocks are still built by the warm-up
against this session's integrals, so what carries over is the correlation structure, not any
operator. `Dmrg.export_isometries()` is the inverse and emits the same format.

```python
iso, disc = dets_to_isometries(dets, ncas, Dmax=64)
e, dw = Dmrg(h1e, eri, ecore, sum(nelec), 0, gpu=True).trial_mps(iso, max_bond=64, n_sweeps=4)
```

They are validated before the session is touched — sector-ordering, sector purity of every
kept state, adjacent sites naming the same basis, `CᵀC = 1` — and a bad one raises rather than
renormalizing against a mislabelled basis, which would be a wrong energy with no crash. What it
buys, LiH/STO-3G after **one** sweep: a CISD start lands within 5.4e-06 of FCI, where the best
cold start at the same bond dimension is 2.5e-03.

One thing the engine side deliberately cannot check: **the eq. 13 phase is invisible to it.**
Bipartitioned at a bond the phase factorizes into a diagonal ±1 gauge on the renormalized states,
so it changes the basis vectors but never their span, never the singular values, and therefore
never the trial energy (`test_ci_trial.test_the_trial_is_blind_to_the_eq13_phase` asserts this as
an invariant). The numpy energy check above is the only place that error is ever visible.

Gates: `ctest -R ci_to_mps` for the decomposition (pure numpy — neither a GPU nor the built
extension), `ctest -R compop_trial` for the engine side (no pyscf), and `test_ci_trial.py` for the
join.

### Storing an MPS

`gpu_dmrg.state.io` is the file and `gpu_dmrg.state.Mps` is the object over it. Both are pure numpy, so an MPS
can be written, read and inspected on a machine with neither pyscf nor the extension.

**Block-sparse, because the symmetry already says most of the array is zero.**
`q_left = q_phys + q_right`, so a left sector plus a physical index fixes the right sector and
everything outside that is exactly zero. The file stores the charge-allowed blocks plus one
`(N, 2Sz)` table per bond, as an `.npz` with a JSON header — numpy only, no new dependency. On
CISD states that is 13–20% of the dense elements (the table below). At these sizes the JSON header
and the compressor's own overhead are most of the file, so the fill is the number that describes
the format and the KiB is not.

```python
from gpu_dmrg.state.io import save_mps, load_mps, save_isometries, load_isometries

save_mps(path, tensors, bond_qs, n_elec=14, two_sz=0)     # dets_to_mps's output
tensors, bond_qs, meta = load_mps(path)

save_isometries(path, drv.export_isometries(), norb)           # the engine's env basis
iso, meta = load_isometries(path)                              # ready for trial_mps
```

`tensors` is a list of length `norb` with `None` at absent sites, so `tensors[k]` is always site
`k` and a gap stays visible. Extra keywords go into the header verbatim, and come back in `meta`.

Round trips are **bit-exact**: blocks are stored and replaced verbatim, with no re-sorting on load
— which is deliberate, since re-sorting a bond table renames every kept state while leaving all
the dimensions lining up. The loader re-derives the charge rule from the tables in the same file
rather than trusting the block records, and refuses a physical basis that is not this build's
`QLOC`, because then the site index means something else.

**The object.**

```python
from gpu_dmrg.state import Mps

mps = Mps.from_ci(dets, norb, Dmax=64)     # a state; also .from_engine(...) or .load(path)
Mps.from_isometries(export_isometries(), norb)     # a basis — see below; it will not measure
mps.isometries()      mps.save(path)         # what trial_mps takes; the file
mps.to_fcivec()     mps.amplitude(occ)     # a PySCF FCI-shaped array; one coefficient
mps.dets()          mps.print_dets()       # the leading determinants; the same as a table
mps.to_quimb()      Mps.from_quimb(tn)     # a quimb MPS of symmray arrays
mps.overlap(other)  drv.overlap(a, b)      # <a|b> in the engine; runs, stored states, or mixed
mps.order           mps.reorder            # site k holds orbital order[k]; how it was ordered
mps.n_elec  mps.two_sz  mps.nelec  mps.max_bond  mps.bond_dims  mps.origin  mps.is_measurable
mps.order           # site k holds original orbital order[k], or None for orbital order
mps.sparsity()      mps.canonical_error()  mps.fci_dim()
```

`from_ci` takes the same cuts and permutation the guess path uses — `order=`, `max_dets=`,
`min_coeff=` — and records the order it applied, so a reordered MPS can say what it describes.

The solver hands one back rather than a dict of arrays, and the CAS object carries the same call:

```python
mps = solver.export_state()      # the converged state, centre included, orbital order stamped
mps = mc.export_state()          # DMRGSCF/DMRGCASCI, straight through to the fcisolver
```

That is the whole public surface: what comes out is a wavefunction. The isometries are reachable
as `mps.isometries()`, which is what `Dmrg.trial_mps` takes.

It reimplements nothing — `state.io` owns the file, `state.ci` owns the conversion — so there is
one code path under the gates.

**One class covers both, because they are all MPS.** A wavefunction and an environment basis have
the same tensors, the same bond tables, the same canonical form and the same file on disk;
everything structural above works on either. What differs is whether the collection is a state or
a frame of isometries — which is not visible in the tensors, so `origin` records it and
`is_measurable` reads it. That is why only `to_fcivec` and `amplitude`, the two operations that
actually need a wavefunction, are gated at all.

Of the three checkers, `sparsity()` returns
`(block elements, dense elements)`, `canonical_error()` returns `max |X − I|` **per site** (take
the max yourself, as `mps/01-inspect_a_file.py` does) and `fci_dim()` is the string-pair count `to_fcivec`
would walk. `canonical_error` needs a *complete* MPS: the check is structural, but an exported
basis has no site 0 to start from.

**A complete MPS describes itself.** Bond 0 is one-dimensional and holds `(n_elec, 2Sz)`, so
`n_elec`/`two_sz`/`nelec` are read *off the state* instead of being passed in and possibly
disagreeing with it. A partial one takes them from the header if they were recorded.

**Whether it can be measured is a fact about where it came from, so it is recorded rather than
inferred.** `Dmrg.export_isometries()` gives the environment isometries — sites 1..K−2, no edges
and no retained centre. That stores and starts a run, but it is not a wavefunction, so
`to_fcivec` and `amplitude` refuse it (`origin` `'engine-env'`); `is_measurable` answers without
raising. The refusal is on `origin` and not on the site count, because a hand-completed basis would pass a
site count and still not be a state. `Mps.from_isometries` is the constructor, named for what it
holds rather than for the call it came from.

**`Dmrg.export_state()` is the route that carries the centre**, and `Mps.from_engine` turns it
into an `'engine'` state that measures like a CI-built one:

```python
drv.compute(max_bond=64, n_sweeps=8)
mps = Mps.from_engine(drv)                    # the retained state, centre included
mps.to_fcivec()                               # works — this one is a wavefunction
mps.save('converged.mps.npz')
```

The two routes do not compose into one, which is why there are two rather than a basis plus an
optional centre. `from_engine` also absorbs a parity: an odd `n_sweeps` ends going forward and
leaves the centre at bond K−2 with the *system* side fresh (left-canonical), an even one ends
backward at bond 0 with the *environment* side fresh (already right-canonical). Either way what
comes back is the same right-canonical form, and `meta['regauged']` says whether the re-gauge was
needed. [`docs/content/docs/examples/mps.mdx`](../docs/content/docs/examples/mps.mdx) carries the reasoning behind both.

**The bond widths depend on that parity; the state does not.** A decimation keeps
`min(4M, max_bond)` states whether or not the last of them carry weight, so a backward-ending run
comes back at the engine's env widths and a forward-ending one at the Schmidt ranks — on
H2O/STO-3G at `max_bond = 64` that is `[1, 4, 64, 64, 64, 16, 4, 1]` against
`[1, 4, 16, 29, 19, 16, 4, 1]` for the same state. Both are right-canonical, the energies agree to
1e-14 and the Schmidt spectra agree bond for bond; `state.ci.mps_schmidt_weights(tensors)` shows
the padding as zeros at the tail of a bond.

**Overlaps run in the engine, not here.** `drv.overlap(a, b)` takes two runs, two stored states or
one of each, and contracts them on the engine's own block-sparse form: a run is read in place (its
isometries and centre, from the pager under OOC), a stored state goes in as its state dict
(`Mps.export_state()`), copied in once, and nothing is densified. It runs on the session's GPU when
there is one. `mps.overlap(other)` is the same call without a session, and takes an `Mps` or a run.
A spin-adapted run is read as the U(1) state of its 2Sz = 2S member. The typical use is a lower bond
dimension against a higher one:

```python
lo = Mps.load('d500.mps.npz')
drv.compute(max_bond=1200, n_sweeps=20)
drv.overlap(lo.export_state(), drv)          # signed and not normalized; both are normalized here
lo.overlap(drv)                               # the same
```

Different `(N, 2Sz)` gives 0. Different orbital counts raise, and so do two recorded orbital orders
that differ; an unrecorded order cannot be checked.

**`to_fcivec` has a size guard**, because it walks every site once per (α, β) string pair — 4,900
pairs in 0.13 s, 63,504 pairs in 13 s. The cap is 100,000 pairs, `max_dim=` overrides it, and
`fci_dim()` is the number it checks. **`dets()` is what to use past that** — it searches the
isometries instead of enumerating the sector, so its cost follows the number of determinants above
the cutoff rather than the size of the FCI space. The file's `center` slot stays reserved and
unused: a canonicalized state carries its weight in site 0, so an engine state is an ordinary
complete MPS on disk. The file is format version 2 and records its symmetry (`"u1"`); files of
another version are refused, not converted.

**What truncation actually costs.** H2O/STO-3G, all 7 orbitals active so pyscf's own CISD is the
reference (E(CISD) = −75.011941214207), the same wavefunction converted, stored and read back at
each `Dmax` (`mps/03-truncation_cost.py`):

| `Dmax` | max bond | discarded | fill | file | dE from CISD |
|---|---|---|---|---|---|
| 2 | 2 | 1.3e-02 | 20% | 2.4 KiB | +2.59e-02 |
| 4 | 4 | 6.2e-03 | 20% | 2.8 KiB | +1.49e-02 |
| 8 | 8 | 5.1e-04 | 15% | 3.7 KiB | +9.59e-04 |
| 16 | 13 | 7.1e-36 | 13% | 4.1 KiB | −2.84e-14 |
| none | 13 | 7.1e-36 | 13% | 4.1 KiB | −2.84e-14 |

The energy error tracks the discarded weight, and the fill barely moves: *which* blocks exist is
decided by (N, 2Sz) conservation, not by the bond dimension, so truncation makes the blocks
smaller rather than fewer. The last two rows are the same file because this state's widest
Schmidt rank is 13 — above that `Dmax` stops binding.

**Reading a state back out as determinants.** `mps.dets()` returns `(occ, coeff)` — an
`(ndet, norb)` uint8 array of 0/1/2/3 and the coefficients in PySCF's convention, largest first —
and `mps.print_dets()` is the same as a table with the weights and the running total.
`pyscf_encoding=True` returns spin-orbital bitstrings rather than occupations.

`coeff_cutoff` defaults to `1e-3` and `print_dets` shows `show_limit=100` rows. block2's
`get_csf_coefficients` defaults to a coarser `cutoff=0.1`.

`coeff_cutoff=0.0` keeps everything, which is an exponential walk. The search raises with the
orbital it gave up at when its frontier passes `frontier_bytes`, so a cutoff set too low reports
rather than being killed. By default that is 90% of the memory free at the call (the Slurm job's
limit, or `MemAvailable`), and `max_frontier` adds a cap on live prefixes if you want one. Each
live prefix costs a row the width of its bond sector, so the frontier and not the output is what
sets the memory.

**A list you already have.** `reference_set=` returns the coefficients of the determinants you
pass, instead of searching for any — block2's `given_dets`. Same sweep with the branching removed:
it follows the one digit each determinant names, and rows sharing a prefix share its work.

```python
occ, coeff = mps.dets(coeff_cutoff=1e-4)     # search
occ, coeff = mps.dets(reference_set=occ)     # exactly these, on another state
```

No cutoff applies, so a determinant the search would have pruned comes back exact. Rows come back
in the order given rather than sorted, so they stay aligned with the list, and `max_dets` is
refused because the set is already the budget. `'0ab2'` strings, `0/1/2/3` occupations, packed
ints and PySCF `(alpha, beta)` pairs are all accepted, in the same orbital order the return uses.
A determinant outside the state's `(N, 2Sz)` raises rather than returning the exact zero its
amplitude is.

**On a GPU, and over MPI ranks.** Three arguments are for searches the host path is too slow
for or cannot hold. None of them changes which determinants come back.

```python
occ, coeff = mps.dets(coeff_cutoff=1e-6, device="gpu")      # on the current CUDA device
rows, coeff = mps.dets(coeff_cutoff=1e-6, packed=True)      # (alpha, beta) strings, uint64
occ, coeff = mps.dets(coeff_cutoff=1e-6, device="gpu", comm=comm)                # list on rank 0
rows, coeff = mps.dets(coeff_cutoff=1e-7, device="gpu", comm=comm, gather=False) # a share a rank
```

- `device="gpu"` runs the search through cupy, an optional dependency:
  `pip install -e 'python/[gpu]'` adds `cupy-cuda12x`; for another CUDA, install its cupy. The
  frontier is held in device memory. Past `frontier_bytes`, by default 90% of the device's free
  memory, the search goes on in parts, with the rest of a level waiting on the host, so it does
  not raise. Coefficients agree with the host's to ~1e-16, and rows of equal |coeff| may come in
  another order. `reference_set` is read on the device too.
- `packed=True` returns `(strings, coeff)` with `strings` an `(ndet, 2)` uint64 array: PySCF's
  `(alpha_str, beta_str)`, orbital k at bit k. That is 24 bytes a determinant against
  `norb + 8`. Up to 64 orbitals, not with `pyscf_encoding`, and `reference_set` reads it back.
- `comm`, an mpi4py communicator, shares the search over its ranks. Every rank makes the same call
  on the same MPS. Rank 0 walks the heaviest prefixes of each level and deals the rest out by
  weight, and each rank walks its share, on its own GPU with `device="gpu"`; two ranks on one GPU
  are refused. `gather=True`, the default, merges the shares on rank 0, and the other ranks
  return `None`. `gather=False` leaves each rank its own share, sorted, with `max_dets` counted
  over all ranks: for lists one host cannot hold. Not with `reference_set`.

A 50-site hydrogen chain from saved states, `packed=True`, one A100 64 GB per GPU on Leonardo:

| state, cutoff | dets | 1 GPU | 4 GPUs, gathered | 32 GPUs, shares |
|---|---|---|---|---|
| D2000, 1e-6 | 856M | 33.8 s | 19.8 s | |
| D5000, 1e-6 | 1.32G | 112.0 s | 44.6 s | |
| D5000, 1e-7 | 12.57G | | | 39.8 s |

At D5000 and 1e-6 one GPU peaks at 59.7 GiB of host memory, packed. At 1e-7 the 12.57G
determinants are ~300 GB packed, so they stay on the ranks: at most 24.6 GiB a rank.

**Both encodings return the same coefficient.** The Eq. (13) phase is applied before the encoding
branch, so `coeff` is in PySCF's convention either way — the MPS's occupation-order amplitude
never leaves the function. What `pyscf_encoding` switches is the determinant: `False` gives one
digit per *spatial* orbital (`0/1/2/3`), `True` gives packed *spin-orbital* bits, alpha at
`0..norb-1` and beta at `norb..2*norb-1`. The `0/1/2/3` digit packs a spatial orbital's alpha and
beta bits together, which looks interleaved, but the sign on it is the blocked one. Representation
and phase convention are separate choices.

**Orbital order.** A reordered run's MPS is in site order: site k holds original orbital
`order[k]`, so a determinant printed off it is in a labelling only that run knows.

```python
mps.order    mps.reorder         # the map, and how it was produced (solver.export_state() records them)
mps.dets()                       # original orbital order through mps.order, sign included
mps.dets(order=order)            # the same for an MPS that kept no map
```

`Mps.order` is used automatically when recorded, so a stored MPS reads back in orbital order with
nothing passed. Without a map the occupations stay in site order; when the MPS says it was
reordered but kept none, `dets` warns rather than guessing.

This is not a column permutation. Relabelling fermion operators carries the parity of the
inversions of the occupied orbitals, counted per spin channel because the coefficients are in
PySCF's convention. A closed-shell determinant is always `+1` — alpha and beta occupy the same
orbitals, so the two counts cancel — so an unsigned permutation is right on closed shells and
wrong on open ones. LiH/STO-3G solved twice, once on integrals permuted by `[5, 2, 0, 4, 1, 3]`,
both runs at FCI to 1e-14, over the 60 determinants above 1e-4
(`mps/09-orbital_order.py`):

| read-out | determinants shared | coefficients agreeing |
|---|---|---|
| as the MPS holds it | 35 / 60 | 0 |
| columns permuted, no sign | 60 / 60 | 38 |
| `order=`, sign included | 60 / 60 | **60** |

The middle row is why the sign is gated: the determinant set is completely right and most of the
coefficients are, so nothing about it looks broken.

`max_dets=M` takes the top M instead, finding a cutoff if none is given. Asking for more than the
state has returns a shorter list, not an error. It is a diagnostic rather than a production knob,
and block2 offers no equivalent.

The cut is exact rather than sampled, and the walk is a sweep whose cost tracks the number of
surviving determinants rather than the FCI dimension.
[`docs/content/docs/examples/mps.mdx`](../docs/content/docs/examples/mps.mdx) carries the reasoning behind both. The
procedure keeps block2's name, sampling, although nothing here is drawn at random — block2's
author says the same of theirs in
[block2-preview#22](https://github.com/block-hczhai/block2-preview/issues/22#issuecomment-1292325697):
*"We are not doing any sampling here. This is an exhaustive searching algorithm."* That comment is
also why the argument is `coeff_cutoff` and not `cutoff`, and why the table carries a weight
column of its own: the printed value is the coefficient, and the weight is its square.
[arXiv:2102.12703](https://arxiv.org/abs/2102.12703) takes determinant amplitudes out of a DMRG
wavefunction to feed coupled cluster; [arXiv:2310.03920](https://arxiv.org/abs/2310.03920) is
block2's own account of the determinant and CSF coefficients.

H2O/STO-3G CISD, all 7 orbitals active (`mps/08-determinants_from_an_mps.py`):

| cutoff | dets | weight | dE (frozen) | dE (subspace) |
|---|---|---|---|---|
| 1e-1 | 1 | 0.97449036 | +4.89e-02 | +4.89e-02 |
| 1e-2 | 25 | 0.99995085 | +1.58e-04 | +1.57e-04 |
| 1e-3 | 29 | 0.99999691 | +7.79e-05 | +7.79e-05 |
| 1e-4 | 47 | 1.00000000 | +3.46e-08 | +3.45e-08 |
| 1e-5 | 49 | 1.00000000 | −2.84e-14 | −1.07e-11 |

Both energies are against E(CISD). `dE (frozen)` keeps the MPS coefficients and drops the rest;
`dE (subspace)` rediagonalizes H in the span of the selected determinants. Only the second is
monotone in the cutoff.

Runnable: [`examples/python/mps/`](../examples/python/mps/) — ten short ones, from
`00-save_and_load.py` through `09-orbital_order.py`, all on H2O/STO-3G except `09` (LiH). Read
`02-state_or_isometries.py` first if you only read one. `docs/content/docs/examples/mps.mdx` is the same
material as prose.

Gates: `ctest -R mps_io`, `ctest -R mps_state`, `ctest -R mps_dets` and `ctest -R mps_quimb`.
The first three are pure numpy; the fourth skips without quimb and symmray. All are registered
on their own rather than through the pytest directory loop for the same reason `ci_to_mps` is:
a build failure must not be able to mask them. `ctest -R mps_dets_block2` checks
the read-out against block2's `get_csf_coefficients`; it skips unless block2 is installed, and is
registered so an absent block2 reports Skipped rather than green. The `device="gpu"` cases in
these files run with cupy and a GPU and skip otherwise; the T4 job in CI installs the `[gpu]`
extra. `ctest -R mps_dets_mpi` runs `comm=` at 2 and 3 ranks against the serial call.

### Bond-dimension ladders: drive the session, not the solver

`project()` re-optimizes a retained MPS at a new `max_bond`, up or down, resuming with **no
warm-up** — the first sweep's decimation performs the projection and the rest re-optimize —
so a ladder costs one warm-up in total rather than one per rung. It lives on the engine
session, `gpu_dmrg.Dmrg`, and **there is deliberately no `DMRGCI.project()`**:

```python
import numpy
from gpu_dmrg import Dmrg
from pyscf import ao2mo

h1e, ecore = mc.get_h1eff()                                  # ONCE — see below
eri = numpy.ascontiguousarray(ao2mo.restore(1, mc.get_h2eff(), mc.ncas))
na, nb = mc.nelecas
drv = Dmrg(numpy.ascontiguousarray(h1e), eri, float(ecore), na + nb, na - nb, gpu=True)

e, dw = drv.compute(256, 20, e_conv=1e-9)
for m in (128, 64, 32):
    e, dw = drv.project(m, 8, e_conv=1e-9)                   # (E, dw) pairs to extrapolate
```

Two reasons it is the session and not the fcisolver:

* **A passthrough cannot be made safe.** The solver holds no reference to the `mcscf.CASCI`
  that owns it, so `mc.fcisolver.project(64)` would silently desynchronize the driver:
  `mc.e_tot` and `mc.ci` keep their pre-projection values while `make_rdm*` returns the
  projected state, because the engine's measurement cache follows the MPS. Measured on
  N2/cc-pVDZ CAS(8,8), 16 → 64, `mc.e_tot` ends **35.5 mHa** away from the state its own RDMs
  describe — and `mc.cas_natorb()` consumes that mixture without complaint.
* **`mc.get_h1eff()` is not byte-reproducible** for a fixed `mf`, so re-deriving integrals per
  rung puts every rung on a slightly different Hamiltonian. Computing them once and handing
  them to one session is the only way a ladder compares like with like.

A projected ladder is **not** simply a cheaper substitute for independent runs, in either
direction: ramping up carries a trap on stretched N2/cc-pVDZ CAS(10,10) (32 → … → 256 ends
77 mHa above a cold M=256 run, at `dw = 0`) and *escapes* one on stretched N2/STO-3G CAS(6,6),
where a cold M=64 run lands in a septet 5.4e-02 high while the projected ladder reaches exact
CI. Both are gated in
[test_project_ladder.py](../tests/python/test_project_ladder.py). Compare the two before
trusting either — [examples/compop/convergence_ladder.py](../examples/compop/convergence_ladder.py)
does exactly that as its `cold` and `ramp` strategies.

**These describe whatever state the sweep retained, so validate the state first.** All three
are built from the same measurement pass as the RDMs, and they have *no self-check of their
own*. Historically that mattered a great deal: while the retained-state defect was open
(fixed 2026-08-05, §8), BeH2 CAS(4,4) gave `S1 = [0.0248, 0.0008, 0.0139, 0.0139]` with max
MI 0.0123 on a good run and `[0.0136, 0.6931, 0.9164, 0.3446]` with max MI 0.6382 on a bad
one — a **52× inflated** entanglement picture, with every structural bound (non-negativity,
MI diagonal zero, MI symmetry, `S1 ≤ ln 4`, `S1s ≤ ln 2`) satisfied in *both* cases. None of
those bounds is a detector; the energy-reconstruction invariant in §8 is.

Two things worth keeping from that episode, now that it is fixed. `0.693147 = ln 2` exactly,
an occupation pinned at ½, is the fingerprint of a scrambled state rather than a physical
result. And the one cross-check that *does* have teeth is gated in the suite: for a
number-conserving state the one-spin-orbital density matrix is `diag(1−n, n)`, so
`spin_orbital_entropy()` must equal the binary entropy of the `make_rdm1s` diagonal — it
matches to 1e-16, which is how we know the entropy code itself was faithful all along and was
merely reporting the state it was given.

One tie between the two passes *is* checkable and is gated: for a number-conserving state
the one-spin-orbital density matrix is `diag(1−n, n)`, so `spin_orbital_entropy()` must equal
the binary entropy of the `make_rdm1s` diagonal — it matches to 1e-16, which is how we know
the entropy code itself is faithful and merely reporting bad RDMs.

Reference material: [VALIDATION.md](VALIDATION.md) for what has been gated and against
what, and [docs/content/docs/api.mdx](../docs/content/docs/api.mdx) for the engine's own API and the full table of
tuning gates. Deliberate limitations: single root, point-group symmetry ignored, no
3-/4-RDMs or NEVPT2.

## 7. Stock pyscf helpers — what already works

`DMRGCASCI` / `DMRGSCF` return **stock pyscf objects** with only `fcisolver` swapped: not
subclasses, not wrappers (above one rank, a subclass that only adds the two sync hooks below;
on a UHF reference, one that adds the ⟨S²⟩ line below).
So `mc` is a real `mcscf.CASCI` / `CASSCF` / `UCASCI` / `UCASSCF`
(or the `SymAdapted*` variant when `mol.symmetry` is set) and every helper pyscf gives those
classes is already there — nothing needs adding on this side. That property is gated by
`StockPyscfHelpers` in [tests/python/test_contract.py](../tests/python/test_contract.py),
which fails if anything here ever shadows a pyscf method.

**Two hooks above one rank, on pyscf's own extension points.** Under `mpirun`/`srun` with more
than one rank, `_sync_macro_` sets `mc.callback` (chained onto any existing one) and overrides
`_finalize` in a subclass of the object's own class. Both re-broadcast rank 0's orbitals — the
first per macroiteration, the second after canonicalization. They exist because every rank runs
its own SCF and its own orbital optimization, and a degenerate active space (the normal case for
DMRG) leaves the orbital *basis* undetermined, so ranks silently diverge by **order unity** in
`mo_coeff`; `sync_orbitals` carries the measurements.

Neither is a stock method: `callback` is pyscf's documented per-macroiteration hook, and
`_finalize` is `CASBase._finalize`, the end-of-run hook pyscf's own subclasses override — it is
the last statement of both `CASCI.kernel` and `CASSCF.kernel`, after canonicalization and after
`self.mo_coeff` is assigned. So `kernel`, `casci` and everything else on the stock list stay
pyscf's own functions, and the property above holds without an asterisk. **Nothing at all is
installed in a serial run**, except the ⟨S²⟩ line below.

`_finalize` and `_sync_micro_`'s `rotate_orb_cc` are on the class, so the copies `as_scanner()`
and `density_fit()` make run them on themselves (#43).

**One hook on a UHF reference, at any rank count.** A `UCASCI` / `UCASSCF` object also gets
`_SpinSquareLogged`, another `_finalize` override. pyscf's own end-of-run line prints core plus
active space as ⟨S²⟩, without the terms that couple them. This logs the three parts and their
sum on the next line, at NOTE, the same level:

    S^2 of core = ...  S^2 of cas = ...  core-cas = ...  S^2 = ...

The sum is what `gpu_dmrg_scf.spin_square(mc)` returns (§8). Skipped below NOTE and under
`want_s2 = False`.

(Hooking `casci` instead would have been a bug: on `CASCI` it delegates to `kernel`, but on
`CASSCF` it is a different method entirely — the inner per-macroiteration CASCI step.)

**Consequence: above one rank the constructors are COLLECTIVE.** `DMRGCASCI(...)` and `DMRGSCF(...)`
broadcast the orbitals as part of construction, so **every rank must call them, in the same order**.
Building one inside `if rank == 0:` deadlocks — rank 0 enters a communicator-wide broadcast alone
while the others wait somewhere else. (Observed while writing `twogpu_2rank.py`: both ranks spinning
at ~105% CPU with 0% GPU utilisation, indefinitely.)

If you genuinely need an mcscf object on one rank only — a single-rank reference inside a multi-rank
job, say — use the dmrgscf-native pattern instead and give it a sub-communicator:

```python
solo = COMM.Split(0 if rank == 0 else MPI.UNDEFINED, rank)
if rank == 0:
    mc = mcscf.CASCI(mf, ncas, nelecas)      # never reaches _install
    mc.fcisolver = DMRGCI(mol, max_bond=400)
    mc.fcisolver.comm = solo                 # size 1 -> every collective is a no-op
    e = mc.casci()[0]
```

Through the shortcuts, pass it at construction — `DMRGCASCI(mf, ncas, nelecas,
solver_kwargs={'comm': sub})`. `_install` decides the orbital sync and the two rank hooks from
the solver's communicator, and it builds the solver itself, so a comm assigned afterwards arrives
after those decisions are made.

Measured on N2/6-31G CAS(4,4) and H4/6-31G CAS(2,2):

| helper | works | notes |
|---|---|---|
| `mc.sort_mo(caslst)`, `mcscf.sort_mo` | yes | pure orbital algebra, no CI solve. See [defined_caslst.py](../examples/python/defined_caslst.py) |
| `mc.sort_mo_by_irrep({...})` | yes | needs `mol.symmetry=True` (it lives on the `SymAdapted` subclass). The *solver* still ignores irreps — see §8 |
| `mcscf.avas.avas`, `mcscf.dmet_cas.guess_cas` | yes | SCF-side orbital selection, never touches the CI |
| `mcscf.project_init_guess(mc, mo)` | yes | |
| `mc.analyze()` | yes | skips only the "largest CI" section, since `large_ci` is deliberately absent. Natural occupations, orbital overlaps and Mulliken all print |
| `mc.make_rdm1()`, `make_rdm12()` | yes | cached in the session — **+0** extra DMRG runs |
| `mc.canonicalize()`, `canonicalize_()` | restricted only | **+0** extra DMRG runs. **Unrestricted: raises — and it is pyscf's gap**, `UCASCI` defines no `canonicalize` and inherits the restricted one, which assumes an int `ncore` |
| `mc.cas_natorb()`, `cas_natorb_()` | restricted only | **+1 extra DMRG run.** `transform_ci_for_orbital_rotation` is absent by design, so pyscf falls back to re-solving (casci.py:348). **Unrestricted: pyscf raises `RuntimeError('TODO: UCAS natural orbitals')`** (addons.py:785) |
| `mc.as_scanner()` | yes | one solver, one live session, re-solved per geometry — the retained state always tracks the last point |
| `mc.frozen = n` | yes | converges to pyscf's matching CASSCF to ~1e-09 on N2/cc-pVDZ CAS(4,4) |
| `mc.density_fit()` | restricted only | ~1e-09 vs pyscf's matching *DF* CASSCF on N2/cc-pVDZ CAS(4,4) — compare against DF, never the conventional result. **Unrestricted: raises, and it is pyscf's gap** — `mcscf/df.py:307` does `nao, nmo = mo.shape`, which cannot unpack the (alpha, beta) pair |
| a density-fitted *mean field* | restricted only | `scf.RHF(mol).density_fit()` routes through the shortcuts to `DFCASSCF`/`DFCASCI` and matches pyscf to 1e-10. **On UHF there is no DF-UCASSCF upstream**: pyscf calls `mf.undo_df()` and warns, so you keep DF orbitals with conventional active-space ERIs. Deliberate, and the warning reaches you — but only above `verbose=0`. See the dispatch note above |
| `mc.get_grad()` | restricted only | the orbital gradient, built from our `make_rdm12s`; `|grad| ~ 3e-06` at convergence. `UCASSCF` has no `get_grad` upstream at all |
| `mc.nuc_grad_method().kernel()` | yes | CASCI matched pyscf to **4.9e-10**, CASSCF to 2.7e-06 (its orbitals differ at `conv_tol`). **But see the caveat below** |
| `mc.dump_chk(...)` | CASSCF only | pyscf's own API: `CASCI` has no `dump_chk`, and `CASSCF.dump_chk` takes a required positional argument |
| `mcscf.spin_square(mc)` | **no** | use `gpu_dmrg_scf.spin_square(mc)` — see §8 |
| `nroots > 1`, `state_average_()` | **yes** | up to 10 roots of one sector in one state-averaged DMRG run, the weights of `state_average_` the engine's. CASCI roots match FCI to 1e-9, SA-CASSCF (restricted and `UCASSCF`) pyscf's FCI-based one to 1e-7 |
| `state_average_mix_()` | **yes** | each solver solves its own sector, with one root or several (with its slice of the mix weights). Exact: each state matches its own pyscf CASCI to 0.0e+00 |
| `state_specific_()` | runs, not state-specific | pyscf asks for `state + 1` roots, which run state-averaged with equal weights, and keeps root `state`; a warning says so |
| `fci.addons.fix_spin_()` | **no** | `NotImplementedError`. It injects a `contract_2e` (the one member that must stay absent) and asks for an S² penalty an SZ-only engine cannot apply — silently, both. Rebind the undo: `mc.fcisolver = mc.fcisolver.undo_fix_spin()` |
| a one-orbital active space (`ncas < 2`) | **no** | `NotImplementedError`: a two-site sweep needs at least one bond. Rejected explicitly because the engine does *not* fail on it — it returns a 1e18 sentinel energy while `has_mps()` still reports True |
| `mrpt.NEVPT(mc)`, `large_ci`, CI-vector inspection | **no** | no `nevpt_intermediate`, and no dense CI vector exists to inspect |

**Gradient caveat.** The gradient consumes `make_rdm12`, so it inherits the open RDM defect
(§8). In a run where the defect had fired, the same N2 gradient came out **0.4915** against
pyscf's **0.0619** — a 7× error, with the *energy* still exact to 1e-14. Check the
energy-reconstruction invariant before trusting a gradient; the snippet is in §8.

## 8. Troubleshooting

**`ModuleNotFoundError: No module named 'gpu_dmrg_scf'`** — step 2 was skipped, or you are
running a different interpreter than the one you installed into. Check with
`python -c "import sys; print(sys.executable)"`.

**`ImportError: _compop is not importable`** — step 1 was skipped or the `.so` is
elsewhere. The message lists every directory that was searched. Note that a *sandboxed* or
container build can report success while leaving no artifact behind: confirm with
`ls build/*.so` before believing it.

**`TypeError` from `DMRGCI(mol, 6, 8)`** — a signature trap. `DMRGCI` is the fcisolver and
its signature is `DMRGCI(mol=None, max_bond=1000, e_conv=1e-7, ...)`, so that call silently
means `max_bond=6, e_conv=8`. For "6 orbitals, 8 electrons" you want
`DMRGCASCI(mf, 6, 8)`.

**Several roots** — `DMRGCI(nroots=k, weights=...)` or `mc.state_average_(weights)` solves the
k lowest roots of the target sector (at most 10) in one state-averaged run. `kernel()` then
returns the root energies and one `RootToken` per root, and `mc.ci` holds the tokens. A
U(1) target of 2Sz = 0 holds every spin, so read `spin_square` per root. A warning on stderr
(`near-degenerate at the cut`) means the root above the k-th lies within 1e-4 Ha of it: the
averaged state then depends on which member of the pair the solve keeps, so move the cut.
`trans_rdm12` and NEVPT2 stay out of scope.

**`NotImplementedError: this solver deliberately has no contract_2e`** — something patched
the solver, almost always `fci.addons.fix_spin_()`. An S² penalty cannot be applied by an
SZ-only engine (⟨S²⟩ is *measured*, never imposed), and the injected `contract_2e` is exactly
the member whose absence keeps PySCF out of dense CI algebra — so the constraint would be
ignored while the guard rail came down, both silently. Pick the spin sector with `nelecas` /
`spin` instead and read `measure_s2()`. To recover the solver, note that `undo_fix_spin()`
returns a **new** object rather than mutating in place: `mc.fcisolver =
mc.fcisolver.undo_fix_spin()`.

**`RuntimeError: std::bad_cast` from a `tuning` value** — a *bool* gate was given something
that is not a `bool`. `tuning={'no_compshell': 1}` raises; `tuning={'no_compshell': True}`
works. The message names neither the key nor the expected type, so check the type column of
the gate table in [docs/content/docs/api.mdx](../docs/content/docs/api.mdx). Tristate gates (`ab_offload`,
`form_resident`) *do* take ints — −1/0/1.

**Where do the temporary files go, and what do I clean up after a killed job?** Two places.

*The OOC pages* — one directory per session, `compop_ooc_<host>_<pid>_<8hex>/`, holding every
renormalized block (`blk_L_*.bin`, `blk_R_*.bin`) plus the A/B spill. Many GB at production
sizes. Its root is resolved by this interface as

| order | source |
|---|---|
| 1 | an explicit `DMRGCI(..., scratch_dir=...)` |
| 2 | `$COMPOP_SCRATCH` |
| 3 | **`pyscf.lib.param.TMPDIR + "/dmrg"`** — i.e. `$PYSCF_TMPDIR` → `$TMPDIR` → `/tmp` |

`mc.fcisolver.resolved_scratch_dir()` returns it and `dump_flags()` prints it. Note the
engine's *own* fallback chain ends at `.`, the working directory; this interface never lets
it get that far, which is why a `PYSCF_TMPDIR=/scratch/$USER` puts pyscf's integrals and the
DMRG pages together on one fast filesystem, configured once. Only created when `ooc` is on.

The pager removes its directory from a **destructor**, so a clean exit — including an
uncaught Python exception — leaves nothing. A `SIGKILL`, an OOM-kill, a scheduler timeout or
a node failure never runs it, and the directory survives:

```bash
find "$(python -c 'import gpu_dmrg_scf as g; print(g.default_scratch_root())')" \
     -maxdepth 1 -name 'compop_ooc_*' -type d -printf '%T@ %p\n' | sort -n
```

The name carries the PID, so `ps -p <pid>` distinguishes a live run from a corpse. The random
suffix is deliberate — a crashed run's pages must never be picked up as a warm start — but it
also means every rerun makes a new directory rather than reusing one.

*The MCSCF chkfile* — `DMRGSCF()` / `DMRGCASCI()` create `$PYSCF_TMPDIR/dmrgscf-XXXXXXXX`
because CASSCF would otherwise inherit the SCF's auto-deleted chkfile and lose the result.
That file is **never removed, even on a clean exit** — it holds the checkpoint, which is the
point, but nothing reaps it and the name does not say which molecule it belongs to:

```bash
find "${PYSCF_TMPDIR:-/tmp}" -maxdepth 1 -name 'dmrgscf-*' -user "$USER" -mtime +1 -delete
```

**`COMPOP_WARMUP_BOND` seems to be ignored.** It is, through this interface. `warmup_bond`
travels on `compute()` rather than the constructor and `DMRGCI` always passes it explicitly,
so the explicit kwarg wins over the environment default every time. Set
`solver.warmup_bond` instead — and see the next entry for what it defaults to.

**A run looks converged but the energy is wrong.** Sweep `warmup_bond`. It defaults to 0,
*seed the warm-up at `max_bond`*, and the seed decides which fixed point a strongly
correlated sweep finds — by up to 79 mHa, with `dw = 0`, `converged() == True` and no other
symptom. No seed value is safe in general (§4 has the table; the clean sets for two cells are
disjoint), so this is a diagnostic rather than a setting to tune once: if two seeds disagree,
the higher energy is trapped, and if they agree you have some evidence. `measure_s2()` is the
other cheap check — several of these traps are septets reached from a 2Sz = 0 request.

**`WARN: point-group symmetry is ignored`** — expected and harmless: the engine targets
`(N, 2Sz)` sectors only and has no irrep gate. On a system whose ground state is not the
default `wfnsym`, a symmetry-restricted CASCI and this solver can legitimately converge to
different states.

**CASSCF feels slow.** There is no MPS restart yet, so every macroiteration pays a full
warm-up plus the full sweep schedule. Keep `mc.max_cycle_macro` modest, **loosen
`approx_e_conv`** (not `approx_n_sweeps` — see below), or prefer CASCI on already-good
orbitals. At `mc.verbose >= 4` PySCF also asks for ⟨S²⟩ every macroiteration;
`mc.fcisolver.want_s2 = False` opts out.

**Do not cut the sweep caps to save time.** `n_sweeps` (default 20) and `approx_n_sweeps`
(default 8) are *caps*; `e_conv` / `approx_e_conv` are meant to be what actually stops the
run. A binding cap turns a controlled approximation — "stop once the energy moves by less
than the tolerance" — into an arbitrary one: "stop after N sweeps, wherever you are". On
N2/cc-pVDZ CAS(10,10) stretched at `max_bond = 128`, `e_conv = 1e-5` needs **7** sweeps, and
the former `approx_n_sweeps = 4` stopped at +5.1e-04 against +1.05e-04 converged — five times
worse, feeding exactly that error into the CASSCF orbital gradient. The caps cost nothing
where the solve is easy: at `max_bond = 256` the same system converges in **2** sweeps
whatever the cap is. If CASSCF is slow, loosen the tolerance, which is the controlled knob.

Both defaults were raised on 2026-08-06 (`n_sweeps` 8 → 20, `approx_n_sweeps` 4 → 8). This
was invisible for a long time because at `max_bond = 4**(ncas//2)` the CI is exact and
everything converges in 2 sweeps — and every physics gate in the suite sits at that ceiling.

**`mcscf.spin_square(mc)` raises `AssertionError`** — pyscf's helper calls
`fci.spin_op.spin_square(...)` *without* passing `fcisolver` (`mcscf/addons.py:833`), so it
tries to build RDMs from `mc.ci` as a dense CI vector. `mc.ci` is an opaque token for any
external solver. Use `gpu_dmrg_scf.spin_square(mc)` instead: same signature, and it adds three
parts: the *active space* (measured on the MPS with the α/β MO overlap), the *core*, and the
*core-active* terms that couple them. pyscf's helper leaves out the last, even on its own
objects. All three matter with a UHF reference — on O2 CAS(4,(4,2))/cc-pVDZ (UCASCI) the
solver's bare value reads `2.000000` (a clean triplet!), the physical active part is `2.927145`,
the core adds `1.007969` and the core-active terms `-1.893011`, for a total of `2.042103`. pyscf's
CI vector over core + active gives `2.042103`, and pyscf's helper `3.935114`. The formula is in
the ⟨S²⟩ section of `docs/content/docs/pyscf.mdx`. For a restricted reference it falls through to the plain
measurement, since Cα = Cβ and a doubly-occupied core carries no spin. See
[examples/python/uhf_based_ucasscf.py](../examples/python/uhf_based_ucasscf.py).

**DMRG-CASSCF converged to a different energy than pyscf's CASSCF** — check whether it is
*lower* before assuming a bug. CASSCF is a minimization, so a lower energy is a better
solution. Two distinct things to rule out:

- *~1e-9 differences* are just both optimizers stopping at their own `conv_tol` (1e-7 by
  default), which is ~1e-9 above the true minimum for both. Tighten both, or compare CASCI
  at fixed orbitals, which isolates the CI solver. Section 3 of
  [examples/python/comparison_pyscf_vs_GPU.py](../examples/python/comparison_pyscf_vs_GPU.py)
  demonstrates this.
- *~1e-2 differences* mean different local minima on a genuinely multi-minimum surface, and
  are usually a property of the *reference*, not the solver. O2 singlet CAS(4,6)/cc-pVDZ is
  the canonical trap: it has two UHF solutions, and its π shell is degenerate so the α/β
  orbitals can differ by an arbitrary rotation inside that set — which CASSCF's
  orbital-ordering-based active-space selection then inherits. **This reproduces with pyscf
  alone** (repeated `mcscf.UCASSCF` runs on the same molecule land on −149.578151 or
  −149.602625 depending on the process), so it is not an engine or interface defect and a
  larger `max_bond` cannot help — `dw` is already 0. Converge the SCF tightly (`conv_tol =
  1e-12`) to remove the mid-bifurcation artefact, and fix the active space explicitly with
  `sort_mo` (see [examples/python/defined_caslst.py](../examples/python/defined_caslst.py))
  if you need a deterministic comparison.

**RDMs or ⟨S²⟩ look wrong while the energy is exact** — this was a real engine defect,
**fixed 2026-08-05**, and the check below is worth keeping regardless. The cause was a
*retained-state* problem, not a measurement one: a fully lossless warm-up produced no White
transport in the first sweep, so every bond solved from a cold start, and that cold start
could converge onto an *excited* eigenstate which later sweeps then reproduced
self-consistently. The reported (best-bond) energy was still the ground state's, so nothing
looked wrong. Signature, for recognising it in an old log: sweep energy exact to ~1e-14,
`dw = 0`, 1-RDM traces exactly the electron counts, and yet `Σh·γ + ½Σg·Γ + ecore` off by
~0.1–15 Ha — an *excitation energy* — with a singlet reading back ⟨S²⟩ = 2.000000 exactly.

The invariant that detects it needs no reference wavefunction, so it works at any active-space
size and is the right sanity check on any run whose RDMs you intend to use:

```python
h1e, ecore = mc.get_h1eff()
g2e = ao2mo.restore(1, mc.get_h2eff(), mc.ncas)          # restricted path only
dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
e_rec = (numpy.einsum('pq,pq->', h1e, dm1)
         + 0.5 * numpy.einsum('pqrs,pqrs->', g2e, dm2) + float(ecore))
assert abs(e_rec - mc.e_tot) < max(1e-9, 50 * mc.fcisolver.discarded_weight())
```

Both sides of the old BeH2 CAS(4,4) bracket (bond 12 vs 16, same integrals) are now permanent
C++ gates in `compop_rdm`, together with Li/def2-SVP CAS(5,3); the four atoms in
`tests/python/test_rdm1s.py` are the Python-side regression. See
[examples/python/spin_multiplicities.py](../examples/python/spin_multiplicities.py),
which runs the check on every row.

One caveat that outlived the fix: at *intermediate* bond dimensions — below the exact ceiling
but where `dw` has already reached 0 — a sweep can still settle above the ground state on
some systems (OH CAS(6,7) at bond 32-40, intermittently, ~3e-03). This is issue #5, and it is
now better characterized: the **warm-up seed** decides which fixed point is found, and on the
worst cells measured the spread is 79 mHa (§4 has the table). No seed default fixes it — the
clean sets for different cells are disjoint — so it remains open. Note that the
energy-reconstruction invariant above does **not**
detect it: a trapped state is perfectly self-consistent, so the residual stays at O(dw). Two
things do, and neither needs a reference energy — `measure_s2()`, since the trapped states
here are septets reached from a 2Sz = 0 request, and a second run at a different
`warmup_bond`. [examples/compop/convergence_ladder.py](../examples/compop/convergence_ladder.py)
runs both as a ladder.

**Which GPU is it using?** `mc.fcisolver.dump_flags()` prints the *resolved* device.
`gpu_device=None` (the default) leaves the choice to the engine (`gpu_device="auto"`): above
one rank each rank takes its index on its node, or 0 when the launcher masked it down to one
card, and the run checks that no two ranks share a card; with one rank it is `-1`, the runtime
default = device 0 — so a serial run on a multi-GPU box lands on card 0 unless you set
`gpu_device` explicitly.
