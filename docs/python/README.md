# Installing `exa_dmrg` — the GPU DMRG engine's Python package and PySCF interface

`exa_dmrg` lets stock `mcscf.CASCI` / `CASSCF` / `UCASCI` / `UCASSCF` use the `compop`
GPU DMRG engine as their FCI solver, the way [pyscf/dmrgscf][dmrgscf] swaps in
Block/StackBlock. It is pure Python — [exa_dmrg/pyscf/](../../src/exa_dmrg/pyscf) is the interface, with
the rest of the `exa_dmrg` package beside it (listed in [§2](#2-the-interface)); the
compute lives in the `exa_dmrg._core` C++/CUDA extension built by CMake.

One install provides both: scikit-build-core builds the **extension** `exa_dmrg._core` with
CMake and installs it inside the package, next to the **interface** `exa_dmrg.scf`.

> **Looking for the user documentation?** The docs site has it: the
> **[PySCF interface](../../docs/content/docs/pyscf.mdx)** page (the solver's parameters, several
> roots, MPI, the MPS out, determinants, checks, scope) and the
> **[Python API](../../docs/content/docs/api.mdx)** (the `Dmrg` session, `Mps`, the engine gates).
> *This* file is the install guide, a short reference of the `state.ci` and `state.io`
> functions (§7) and the troubleshooting entries (§8). [VALIDATION.md](VALIDATION.md) has the
> validation record and the test suite.

[dmrgscf]: https://github.com/pyscf/dmrgscf

---

## 0. Prerequisites

- **A CUDA GPU.** The engine is GPU-only by design — there is no CPU-DMRG fallback, and
  the unmaintained CPU path gives *different* (worse-converged) energies, so it is not
  offered as one.
- Python ≥ 3.11, plus `numpy` and `pyscf` ≥ 2.5 (pulled in by step 1).
- The build dependencies of the engine itself: CMake ≥ 3.26, OpenBLAS, MPI (C API — a hard
  dependency even for serial runs), OpenMP, CUDA. The build fetches nanobind. See the top-level
  [README.md](../../README.md).

## 1. Build and install

```bash
just build        # uv sync: builds the extension, installs the package editable into .venv
```

Without uv, `pip install .` from the checkout builds and installs the same package into the
active environment.

- The options of the CMake build go through scikit-build-core:
  `SKBUILD_CMAKE_DEFINE="EXA_DMRG_USE_CUDA=OFF;EXA_DMRG_CUDA_ARCH=80" uv sync`, or
  `pip install . -Ccmake.define.EXA_DMRG_CUDA_ARCH=80`.
- `EXA_DMRG_CUDA_ARCH` defaults to `native`. Set it explicitly to cross-compile or when
  `native` misdetects: `86` (RTX 3090), `80` (A100), `90` (H100).
- If `nvcc` rejects your default compiler (CUDA 12.0 refuses GCC > 12, and many distros
  default to 13+), pin **both** the C++ and the nvcc host pass so one libstdc++ is used
  across the tree:

  ```bash
  SKBUILD_CMAKE_DEFINE="CMAKE_CXX_COMPILER=/usr/bin/g++-12;CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12" uv sync
  ```

§4 checks the result.

## 2. The interface

`just build --extra gpu` (or `pip install '.[gpu]'`) also adds cupy, which
`Mps.dets(device="gpu")` needs; the engine does not.

**Editable on purpose.** `just build` installs the package editable, so edits to
`src/exa_dmrg/` take effect with no reinstall. `uv sync` rebuilds the extension when a C++ or
CMake file changes.

**One package, one module per concern.** The split rule is that code goes in `exa_dmrg.pyscf`
only if it touches a PySCF API *and* is part of the fcisolver surface; everything else has its
own module, so the interface package is the interface and nothing else.

| module | holds | imports pyscf? |
|---|---|---|
| `exa_dmrg.pyscf.fcisolver` | `DMRGCI`, the integral normalizers, the default scratch root | yes |
| `exa_dmrg.pyscf.shortcuts` | `DMRGSCF`/`DMRGCASCI` | yes |
| `exa_dmrg.pyscf.sync` | `sync_orbitals` and the CAS-object hooks that keep every rank on rank 0's orbitals | yes |
| `exa_dmrg.pyscf.spin` | `spin_square` of the whole CAS wavefunction | yes |
| `exa_dmrg.pyscf.guess` | the internal (U)CISD and the `ci_guess` form adapter | yes |
| `exa_dmrg.analysis` | `analyze_convergence`, `rdm_energy_residual` | yes |
| `exa_dmrg.fcidump` | writing an active space out for an external SCI solver | yes |
| `exa_dmrg.launch` | the launcher and the communicator a run uses | no |
| `exa_dmrg.reorder` | orbital-order algebra for analysis (`ordering_cost`, `reorder_integrals`, `invert_order`); the engine chooses and applies the order | no |
| `exa_dmrg._engine` | importing the built extension | no |
| `exa_dmrg.state.ci` | CI wavefunction → right-canonical isometries | no |
| `exa_dmrg.state.io` | the block-sparse MPS file — save/load | no |
| `exa_dmrg.state.mps` | the `Mps` object over the tensors and the QN tables | no |
| `exa_dmrg.state.dets` | a converged MPS read back out as its leading determinants | no |
| `exa_dmrg.state.quimb` | the MPS as a quimb network of symmray arrays, and back | no |

`exa_dmrg` re-exports the fcisolver surface, so `from exa_dmrg import DMRGCI, spin_square`
resolves. It also forwards `Dmrg` and the engine's module functions to the extension, which it
loads on first use (`from exa_dmrg import Dmrg`). Further, `exa_dmrg.pyscf`, `exa_dmrg.analysis` and `exa_dmrg.state` (`Mps`) re-export their
public names. `exa_dmrg.scf` is an alias that re-exports `exa_dmrg.pyscf` with the helpers it
uses, public and private, so `from exa_dmrg.scf import launcher_size, spin_square,
analyze_convergence` resolves too. `launch`, `reorder`, `_engine` and the `state` modules import
neither `pyscf` nor `exa_dmrg._core` at module scope.

`mock.patch.object` replaces a name only where it is looked up: to swap the extension the
solver loads, patch `exa_dmrg.pyscf.fcisolver._import_compop`, not the alias `exa_dmrg.scf`.
`exa_dmrg` is the only top-level name installed.

A module with a `__main__` demo runs with `-m`, since the imports inside the package are
relative:

```bash
uv run python -m exa_dmrg.state.ci
```

`unrestricted_FCIDUMP` is the outbound half of the starting-guess path: it writes an active
space to an FCIDUMP file for an external SCI solver, whose wavefunction then starts the
sweep. Same active space the solver itself consumes — the `(h1e_a, h1e_b)`
and `(eri_aa, eri_ab, eri_bb)` that `UCASCI.get_h1eff()`/`get_h2eff()` return, no reshaping in
between.

```python
from exa_dmrg.fcidump import unrestricted_FCIDUMP

mc = mcscf.UCASCI(mf, ncas, nelecas)
h1, ecore = mc.get_h1eff()
unrestricted_FCIDUMP(h1, mc.get_h2eff(), nelecas, "active.FCIDUMP", h0=ecore)
```

It is a separate module rather than part of `exa_dmrg.pyscf` because it shares nothing with the
fcisolver — no engine import, no session, no MPI — and because the format it writes is **SBD's**,
not one this engine reads: spin-orbital labels alternate spin every index (1,2 = orbital 0
alpha/beta), which is *not* the contiguous alpha-block-then-beta-block convention Qiskit and most
other writers emit. Getting that wrong yields a perfectly well-formed file that the consumer reads
happily and answers wrongly, so it is round-trip gated by
[tests/test_unrestricted_fcidump.py](../../tests/test_unrestricted_fcidump.py) against a
parser that places values by permutational symmetry rather than replaying the writer's loops.

## 3. How `exa_dmrg._core` is located

The interface imports the extension lazily, on the first `kernel()` call, as
`exa_dmrg._core`, which step 1 installed inside the package. No environment variables are
needed.

## 4. Verify

```bash
uv run python -c "
import exa_dmrg
print('package:  ', exa_dmrg.__file__)
print('version:  ', exa_dmrg.version())
"
```

`exa_dmrg.version()` loads the extension.

Then run the smallest end-to-end example — O2 triplet CAS(6,8) against pyscf's own CASCI:

```bash
OMP_NUM_THREADS=4 uv run python -u examples/python/simple_casci.py
```

```
Reference CASCI energy: -149.670911036911
GPU DMRGCI energy:      -149.670911036911
Energy difference:      5.12e-13
<S^2> (measured, SZ engine): 2.000000
```

`OMP_NUM_THREADS` is worth capping on a many-core box: unset, OpenMP takes every core and
tiny active spaces thrash on busy-wait barriers.

The test suite (`just test`), what each file gates and how its defaults were measured are in
[VALIDATION.md](VALIDATION.md) §9.

## 5. Running scripts

The extension exists only in an install, so a script runs in the environment of step 1.
`uv run` uses `.venv` without activating it:

```bash
OMP_NUM_THREADS=4 uv run python -u examples/python/simple_casci.py
```

Putting `src/` on `PYTHONPATH` does **not** help: it can shadow the installed package with a
`exa_dmrg` that has no `_core`.

## 6. Using it

```python
from pyscf import scf
from exa_dmrg import DMRGSCF

mc = DMRGSCF(scf.RHF(mol).run(), 8, 8, max_bond=1000).run()
```

The documentation of the interface is on the docs site:

| page | covers |
|---|---|
| [PySCF interface](../../docs/content/docs/pyscf.mdx) | quick start; every `DMRGCI` attribute and method and the shortcuts' `solver_kwargs`; orbital reordering, `mps_restart`, `ci_guess`, `noise`; several roots and state averaging; MPI; `mc.export_state()` and determinants; checking a run; scope |
| [PySCF interface: design and validation](../../docs/content/docs/pyscf-design.mdx) | the `fcisolver` contract, the measurements behind the defaults, the validation summary |
| [Python API](../../docs/content/docs/api.mdx) | the `Dmrg` session, the `Mps` object, `Mps.dets()`, the engine gates |
| [MPS: determinants, isometries and states](../../docs/content/docs/examples/mps.mdx) | what an `Mps` can be, the file format, the determinant search |
| [Examples](../../docs/content/docs/examples/index.mdx) | the package on one molecule, PySCF included |

Runnable scripts are in [examples/python/](../../examples/python/), the MPS ones in
[examples/python/mps/](../../examples/python/mps/).

## 7. `state.ci` and `state.io`: the free functions

`exa_dmrg.state.Mps` ([Python API](../../docs/content/docs/api.mdx)) is the interface over these
two modules; use it unless you need the arrays themselves. Neither imports pyscf nor the
extension at module scope.

### CI wavefunction → MPS (`state.ci`)

The decomposition follows Li 2021 ([Electron. Struct. **3** 014001](https://doi.org/10.1088/2516-1075/abe192))
§2.2: bipartition at each bond, SVD the coefficient matrix per `(N, 2Sz)` sector, and keep the
*right* renormalized states, the paper's right-canonical form, eq. 11. Its interchange format is a
determinant list.

```python
from exa_dmrg.state.ci import as_dets, cisd_dets, ci_to_dets, dets_to_isometries

dets = cisd_dets(myci)  # (U)CISD amplitudes, no dense FCI vector
dets = ci_to_dets(civec, norb, nelec)  # ... or a dense CI/CASCI vector, or an SCIvector
iso, disc = dets_to_isometries(dets, ncas, Dmax=64)  # ready for Dmrg.trial_mps
```

`as_dets` accepts two encodings of that list and normalizes them to one:

```python
[
    ((alpha_str, beta_str), coeff),
    ...,
]  # bit strings — PySCF's format. Warns above 63 orbitals
(occ, coeff)  # occ an (ndet, ncas) uint8 array of 0/1/2/3, any width
```

Both carry coefficients in PySCF's spin-grouped convention (all `a+` then all `b+`), and
`ci_encoding` applies the eq. 13 phase to occupation ordering to either, so they are the same
wavefunction. `as_dets` also holds the two list-shortening cuts, `min_coeff` (a threshold) and
`max_dets` (a budget); `dets_to_isometries` forwards both. `cisd_dets` reads the (U)CISD amplitudes
directly, where `ci.cisd.to_fcivec` would inflate them to the full FCI dimension first (7.7 GB on
N2/6-31g, 10 TB on N2/cc-pVDZ).

**With `reorder` active, pass the permutation.** Determinants name *orbitals*; an MPS names
*sites*. `dets_to_isometries(..., order=order)` applies `reorder_dets` first, which carries the
fermionic sign. Dropping it leaves every dimension right and moves the energy (by 1.6e-01 Ha on
N2/STO-3G).

The lower-level steps: `ci_encoding` (occupation form and the eq. 13 phase), `dets_to_mps` and
`mps_env_isometries`. `dets_to_mps` sits *below* the phase: it takes `ci_encoding`'s output, not
raw amplitudes.

```python
d, dv = ci_encoding(dets, ncas)
tensors, bond_qs, disc = dets_to_mps(d, dv, ncas, Dmax=64)
iso = mps_env_isometries(tensors, bond_qs)  # sites 1..K-2, what Dmrg.trial_mps takes
```

`tensors[i]` has shape `(D_i, 4, D_{i+1})` with local index `0/a/b/2`; `bond_qs[i]` lists the
`(N, 2Sz)` of bond `i` (the bond *left* of site `i`), so it has `ncas + 1` entries running from
`[qtot]` down to `[(0,0)]`; `disc` is the total discarded weight. The conversion is linear in the
determinant count and in `Dmax`, and its peak buffer, `Θ(ndet · Dmax)`, is the ceiling: 3.4 GB for
1.39 M determinants over 80 orbitals at `Dmax = 100`.

Four checkers: `mps_amplitude(tensors, occ)` (one determinant's coefficient),
`mps_canonical_error(tensors, side)` (`max |Σ_n T_n T_nᵀ − I|` per site),
`mps_to_fcivec(tensors, norb, nelec)` (the whole state as a PySCF FCI-shaped array) and
`mps_schmidt_weights(tensors)` (the squared Schmidt values per bond, for a right-canonical MPS).
`right_canonicalize(tensors, bond_qs, from_site=None)` re-gauges an MPS into right-canonical form
by a sweep of per-sector SVDs.

**Check the energy, not just the amplitudes.** The eq. 13 sign is the one error the other checks
cannot see: dropping it leaves the discarded weight, the amplitudes' reconstruction and the
canonical form unchanged and moves ⟨Ψ|H|Ψ⟩ by ~1e-2 Ha. The engine cannot see it either, since the
phase never changes the trial energy. So contract with pyscf:

```python
from pyscf.fci import direct_spin1

back = mps_to_fcivec(tensors, norb, nelec)  # undoes the eq. 13 phase
h2e = direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)
e = back.ravel() @ direct_spin1.contract_2e(h2e, back, norb, nelec).ravel() + ecore
```

Hand the isometries to the engine with `Dmrg.trial_mps(iso, max_bond, n_sweeps)` on a fresh
session; they are validated before the session is touched.

```python
iso, disc = dets_to_isometries(dets, ncas, Dmax=64)
e, dw = Dmrg(h1e, eri, ecore, sum(nelec), 0, gpu=True).trial_mps(
    iso, max_bond=64, n_sweeps=4
)
```

Gates: `tests/test_ci_to_mps.py` for the decomposition (pure numpy), `ctest --preset cpp-tests -R
compop_trial` for the engine side, and `tests/test_ci_trial.py` for the join.

### The MPS file (`state.io`)

```python
from exa_dmrg.state.io import save_mps, load_mps, save_isometries, load_isometries

save_mps(path, tensors, bond_qs, n_elec=14, two_sz=0)  # dets_to_mps's output
tensors, bond_qs, meta = load_mps(path)

save_isometries(path, drv.export_isometries(), norb)  # the engine's env basis
iso, meta = load_isometries(path)  # ready for trial_mps
```

The file is an `.npz` of the charge-allowed blocks plus one `(N, 2Sz)` table per bond, with a
JSON header: 13–20% of the dense elements on CISD states. `tensors` is a list of length `norb`
with `None` at absent sites, so `tensors[k]` is always site `k`. Extra keywords go into the header
verbatim and come back in `meta`. Round trips are bit-exact: blocks are stored verbatim with no
re-sorting on load, and the loader refuses a physical basis that is not this build's `QLOC`.
`save_mps_roots` / `load_mps_roots` store several roots over one isometry chain: root 0 whole and,
of every other root, the sites and bond tables that differ from root 0's. The file is format
version 3 and records its symmetry (`"u1"`); version 2 files (one state) are read, any other
version is refused.

Gates: `just test tests/test_mps_io.py tests/test_mps_state.py tests/test_mps_dets.py tests/test_mps_quimb.py tests/test_mps_overlap.py`.

## 8. Troubleshooting

**`ModuleNotFoundError: No module named 'exa_dmrg'`** — step 1 was skipped, or you are
running a different interpreter than the one you installed into. Check with
`python -c "import sys; print(sys.executable)"`; `uv run python` is the one of `.venv`.

**`ModuleNotFoundError: No module named 'exa_dmrg._core'`** — step 1 was skipped, or a
`exa_dmrg` from `src/` on `PYTHONPATH` shadows the installed one (§5). Note that a *sandboxed*
or container build can report success while leaving no artifact behind: confirm with
`uv run python -c "from exa_dmrg import _core; print(_core.__file__)"` before believing it.

**`TypeError` from `DMRGCI(mol, 6, 8)`** — a signature trap. `DMRGCI` is the fcisolver and
its signature is `DMRGCI(mol=None, max_bond=1000, e_conv=1e-7, ...)`, so that call silently
means `max_bond=6, e_conv=8`. For "6 orbitals, 8 electrons" you want
`DMRGCASCI(mf, 6, 8)`.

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
the gate table in [docs/content/docs/api.mdx](../../docs/content/docs/api.mdx). Tristate gates (`ab_offload`,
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
find "$(python -c 'from exa_dmrg.scf import default_scratch_root; print(default_scratch_root())')" \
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
symptom. No seed value is safe in general ([VALIDATION.md](VALIDATION.md) §9 has the table;
the clean sets for two cells are disjoint), so this is a diagnostic rather than a setting to tune once: if two seeds disagree,
the higher energy is trapped, and if they agree you have some evidence. `measure_s2()` is the
other cheap check — several of these traps are septets reached from a 2Sz = 0 request.

**`WARN: point-group symmetry is ignored`** — expected and harmless: the engine targets
`(N, 2Sz)` sectors only and has no irrep gate. On a system whose ground state is not the
default `wfnsym`, a symmetry-restricted CASCI and this solver can legitimately converge to
different states.

**CASSCF feels slow.** By default every macroiteration pays a full warm-up plus the full sweep
schedule. `mc.fcisolver.mps_restart = True` reuses the previous MPS instead and
`mc.fcisolver.ci_guess = 'cisd'` starts from a CISD wavefunction; both are off by default because
they can change where a run converges (the PySCF interface page has the numbers). Keep
`mc.max_cycle_macro` modest, **loosen `approx_e_conv`** (not `approx_n_sweeps` — see below), or
prefer CASCI on already-good orbitals. At `mc.verbose >= 4` PySCF also asks for ⟨S²⟩ every macroiteration;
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
external solver. Use `exa_dmrg.spin_square(mc)` instead: same signature, and it adds three
parts: the *active space* (measured on the MPS with the α/β MO overlap), the *core*, and the
*core-active* terms that couple them. pyscf's helper leaves out the last, even on its own
objects. All three matter with a UHF reference — on O2 CAS(4,(4,2))/cc-pVDZ (UCASCI) the
solver's bare value reads `2.000000` (a clean triplet!), the physical active part is `2.927145`,
the core adds `1.007969` and the core-active terms `-1.893011`, for a total of `2.042103`. pyscf's
CI vector over core + active gives `2.042103`, and pyscf's helper `3.935114`. The formula is in
the ⟨S²⟩ section of [the PySCF interface page](../../docs/content/docs/pyscf.mdx). For a restricted reference it falls through to the plain
measurement, since Cα = Cβ and a doubly-occupied core carries no spin. See
[examples/python/uhf_based_ucasscf.py](../../examples/python/uhf_based_ucasscf.py).

**DMRG-CASSCF converged to a different energy than pyscf's CASSCF** — check whether it is
*lower* before assuming a bug. CASSCF is a minimization, so a lower energy is a better
solution. Two distinct things to rule out:

- *~1e-9 differences* are just both optimizers stopping at their own `conv_tol` (1e-7 by
  default), which is ~1e-9 above the true minimum for both. Tighten both, or compare CASCI
  at fixed orbitals, which isolates the CI solver. Section 3 of
  [examples/python/comparison_pyscf_vs_GPU.py](../../examples/python/comparison_pyscf_vs_GPU.py)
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
  `sort_mo` (see [examples/python/defined_caslst.py](../../examples/python/defined_caslst.py))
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
g2e = ao2mo.restore(1, mc.get_h2eff(), mc.ncas)  # restricted path only
dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
e_rec = (
    numpy.einsum("pq,pq->", h1e, dm1)
    + 0.5 * numpy.einsum("pqrs,pqrs->", g2e, dm2)
    + float(ecore)
)
assert abs(e_rec - mc.e_tot) < max(1e-9, 50 * mc.fcisolver.discarded_weight())
```

Both sides of the old BeH2 CAS(4,4) bracket (bond 12 vs 16, same integrals) are now permanent
C++ gates in `compop_rdm`, together with Li/def2-SVP CAS(5,3); the four atoms in
`tests/test_rdm1s.py` are the Python-side regression. See
[examples/python/spin_multiplicities.py](../../examples/python/spin_multiplicities.py),
which runs the check on every row.

One caveat that outlived the fix: at *intermediate* bond dimensions — below the exact ceiling
but where `dw` has already reached 0 — a sweep can still settle above the ground state on
some systems (OH CAS(6,7) at bond 32-40, intermittently, ~3e-03). This is issue #5, and it is
now better characterized: the **warm-up seed** decides which fixed point is found, and on the
worst cells measured the spread is 79 mHa ([VALIDATION.md](VALIDATION.md) §9 has the table). No seed default fixes it — the
clean sets for different cells are disjoint — so it remains open. Note that the
energy-reconstruction invariant above does **not**
detect it: a trapped state is perfectly self-consistent, so the residual stays at O(dw). Two
things do, and neither needs a reference energy — `measure_s2()`, since the trapped states
here are septets reached from a 2Sz = 0 request, and a second run at a different
`warmup_bond`. [examples/compop/convergence_ladder.py](../../examples/compop/convergence_ladder.py)
runs both as a ladder.

**Which GPU is it using?** `mc.fcisolver.dump_flags()` prints the *resolved* device.
`gpu_device=None` (the default) leaves the choice to the engine (`gpu_device="auto"`): above
one rank each rank takes its index on its node, or 0 when the launcher masked it down to one
card, and the run checks that no two ranks share a card; with one rank it is `-1`, the runtime
default = device 0 — so a serial run on a multi-GPU box lands on card 0 unless you set
`gpu_device` explicitly.
