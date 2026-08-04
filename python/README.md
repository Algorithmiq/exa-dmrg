# Installing `gpu_dmrg_scf` — the PySCF DMRGCI / DMRGSCF interface

`gpu_dmrg_scf` lets stock `mcscf.CASCI` / `CASSCF` / `UCASCI` / `UCASSCF` use the `qops`
GPU DMRG engine as their FCI solver, the way [pyscf/dmrgscf][dmrgscf] swaps in
Block/StackBlock. It is a single pure-Python module, [gpu_dmrg_scf.py](gpu_dmrg_scf.py);
the compute lives in the `_dmrg_qops` C++/CUDA extension built by CMake.

So installation is two separate things:

| | what | how |
|---|---|---|
| 1 | the **extension** `_dmrg_qops` | built by CMake, never pip-installed (it is a build artifact) |
| 2 | the **interface** `gpu_dmrg_scf` | `pip install -e python/` |

Step 2 is optional but recommended: without it you must put `python/` on `PYTHONPATH`
(or `sys.path`) in every script.

[dmrgscf]: https://github.com/pyscf/dmrgscf

---

## 0. Prerequisites

- **A CUDA GPU.** The engine is GPU-only by design — there is no CPU-DMRG fallback, and
  the unmaintained CPU path gives *different* (worse-converged) energies, so it is not
  offered as one. See [plan.md](../plan.md) §5.
- Python ≥ 3.10, plus `numpy` and `pyscf` ≥ 2.5 (pulled in by step 2).
- The build dependencies of the engine itself: OpenBLAS, MPI (C API — a hard dependency
  even for serial runs), OpenMP, CUDA, nanobind. See the top-level
  [README.md](../README.md).

## 1. Build the extension

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DDMRG_CUDA_ARCH=native \
      -DPython_EXECUTABLE=$PWD/.venv/bin/python
cmake --build build --target _dmrg_qops -j8
```

- `--target _dmrg_qops` builds just the Python module and skips the C++ test binaries.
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

Success looks like `build/_dmrg_qops.cpython-3XX-<platform>.so`.

## 2. Install the interface

```bash
.venv/bin/pip install -e python/
```

If the venv has no `pip` — one created by `uv venv` does not — use `uv` instead:

```bash
VIRTUAL_ENV=$PWD/.venv uv pip install -e python/
```

**Editable (`-e`) on purpose.** The module is developed in-tree, so an editable install
keeps `__file__` pointing at `python/gpu_dmrg_scf.py`: edits take effect with no
reinstall, *and* the relative lookup in step 3 keeps working.

## 3. How `_dmrg_qops` is located

The interface imports the extension lazily, on the first `kernel()` call, searching in
this order:

1. an ordinary `import _dmrg_qops` — i.e. already on `PYTHONPATH`;
2. the `DMRGCI.module_path` attribute;
3. the `QOPS_MODULEPATH` environment variable;
4. **`<repo>/build`**, resolved relative to `gpu_dmrg_scf.py`.

Step 4 is why a plain checkout needs no environment variables at all. Use `QOPS_MODULEPATH`
when the build tree lives somewhere else (a container image, a shared scratch build).

## 4. Verify

```bash
python -c "
import gpu_dmrg_scf as G
print('interface:', G.__file__)
print('extension:', G._import_qops().__file__)
print('version:  ', G._import_qops().version())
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
ctest --test-dir build -R pyscf_dmrgci --output-on-failure   # or, directly:
OMP_NUM_THREADS=4 python -m pytest -q tests/python/
```

Expect `7 passed, 3 xfailed`. The three `xfail`s are a **known engine defect** on atomic
active spaces, not an interface problem — see
[tests/python/ISSUE-qops-rdm-atoms.md](../tests/python/ISSUE-qops-rdm-atoms.md) and its
standalone reproducer. Cases that drive the engine skip themselves cleanly when no CUDA
device is present, so the suite stays green on a GPU-less machine.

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

Reference material: [VALIDATION.md](VALIDATION.md) for what has been gated and against
what, [docs/api.md](../docs/api.md) for the engine's own API and the full table of tuning
gates, [plan.md](../plan.md) §5 for the deliberate limitations (single root, no MPS
restart, point-group symmetry ignored, no 3-/4-RDMs or NEVPT2).

## 7. Troubleshooting

**`ModuleNotFoundError: No module named 'gpu_dmrg_scf'`** — step 2 was skipped, or you are
running a different interpreter than the one you installed into. Check with
`python -c "import sys; print(sys.executable)"`.

**`ImportError: _dmrg_qops is not importable`** — step 1 was skipped or the `.so` is
elsewhere. The message lists every directory that was searched. Note that a *sandboxed* or
container build can report success while leaving no artifact behind: confirm with
`ls build/*.so` before believing it.

**`TypeError` from `DMRGCI(mol, 6, 8)`** — a signature trap. `DMRGCI` is the fcisolver and
its signature is `DMRGCI(mol=None, max_bond=1000, e_conv=1e-7, ...)`, so that call silently
means `max_bond=6, e_conv=8`. For "6 orbitals, 8 electrons" you want
`DMRGCASCI(mf, 6, 8)`.

**`NotImplementedError: the qops engine is single-root`** — `nroots > 1`, state-average and
state-specific are out of scope. So are `trans_rdm12` and NEVPT2.

**`WARN: point-group symmetry is ignored`** — expected and harmless: the engine targets
`(N, 2Sz)` sectors only and has no irrep gate. On a system whose ground state is not the
default `wfnsym`, a symmetry-restricted CASCI and this solver can legitimately converge to
different states.

**CASSCF feels slow.** There is no MPS restart yet, so every macroiteration pays a full
warm-up plus the full sweep schedule. Keep `mc.max_cycle_macro` modest, lean on
`approx_n_sweeps`, or prefer CASCI on already-good orbitals. At `mc.verbose >= 4` PySCF
also asks for ⟨S²⟩ every macroiteration; `mc.fcisolver.want_s2 = False` opts out.

**`mcscf.spin_square(mc)` raises `AssertionError`** — pyscf's helper calls
`fci.spin_op.spin_square(...)` *without* passing `fcisolver` (`mcscf/addons.py:833`), so it
tries to build RDMs from `mc.ci` as a dense CI vector. `mc.ci` is an opaque token for any
external solver. Use `gpu_dmrg_scf.spin_square(mc)` instead: same signature, and it assembles
the physical total as *active space* (measured on the MPS with the α/β MO overlap) *plus*
*core*. Both corrections matter with a UHF reference — on O2 CAS(4,(4,2))/cc-pVDZ the
solver's bare value reads `2.000000` (a clean triplet!), the physical active part is
`2.903709`, and the core adds `1.006814` for a total of `3.910522` against pyscf's
`3.910533`. For a restricted reference it falls through to the plain measurement, since Cα =
Cβ and a doubly-occupied core carries no spin. See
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

**Which GPU is it using?** `mc.fcisolver.dump_flags()` prints the *resolved* device.
`gpu_device=None` (the default) means the MPI local rank under a launcher, else `-1` =
the runtime default = device 0 — so on a multi-GPU box everything lands on card 0 unless
you set `gpu_device` explicitly.
