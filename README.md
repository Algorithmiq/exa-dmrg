# gpu-dmrg

A from-scratch **Density Matrix Renormalization Group (DMRG)** solver for quantum-chemistry
ground states, written in C++20 with a CUDA (cuBLAS) backend and a Python (nanobind) interface.

The core engine (`qops`) is a fully **block-sparse, GPU-device-resident** implementation of the
σ = HΨ matvec and the block renormalization. It uses **complementary operators** to keep the
operator count at O(K²) and forms the effective Hamiltonian on the fly (batched cuBLAS GEMMs over
quantum-number sector blocks). A second, MPO / Block2-style engine (`mpo`) is kept as a bit-exact
CPU verification oracle. `paper.pdf` is the method reference (arXiv:2311.02854).

## Documentation

The full documentation — a chaptered *Theory & Implementation* guide that ties the DMRG
theory to the engine's data structures and functions, plus the Python API reference — lives
in [`docs/`](docs/) and is published as an internal wiki via GitHub Pages on every push to
`main` ([open the latest deployment](../../deployments/github-pages)).

## Features

- Block-sparse throughout — particle-number / spin-z resolved operators and wavefunction; no dense
  4M intermediates. RHF and UHF (spin-unrestricted) integrals.
- GPU-resident matvec + renormalization via batched cuBLAS GEMMs, **bit-deterministic run-to-run**;
  automatic fallback to a CPU block-sparse executor when no GPU is present (that CPU path is also
  the correctness oracle).
- **MPI operator parallelism** (one GPU per rank, single- and multi-node) with NCCL / CUDA-aware
  collectives when available; a 1-rank run is the serial engine, bit-identically.
- **Out-of-core paging** of renormalized blocks to disk, plus an **A/B host-offload** that keeps
  the dominant operator families out of host RAM at high bond dimension.
- **Session API**: `compute()` retains the converged MPS; measurements run on demand —
  ⟨S²⟩ (incl. the physical UHF convention), spin-resolved 1-/2-RDMs, orbital entropies,
  mutual information, discarded weight — and `project()` re-decimates the retained state to a
  different bond dimension (the bond-dimension–extrapolation workflow).

## Quick start (Python)

```python
import _dmrg_qops as q      # installed by `pip install .`

# h1e, g2e, ecore: active-space integrals (PySCF, chemist notation);
# n_elec, two_sz define the target (N, 2Sz) sector.
drv = q.Dmrg(h1e, g2e, ecore, n_elec, two_sz, gpu=True, ooc=True, n_threads=8)
energy, dw = drv.compute(max_bond=1000, n_sweeps=10, e_conv=1e-7)

s2 = drv.measure_s2()                      # measurements run against the retained MPS
dm1a, dm1b = drv.make_rdm1()
e2, dw2 = drv.project(max_bond=500, n_sweeps=4)   # extrapolation ladder step
drv.cleanup()
```

The complete API — the UHF constructor, every method, and the full engine-gate table — is
documented in [`docs/api.md`](docs/api.md). Complete PySCF-driven runs (N₂, N₃, benzene active
spaces) live in [`examples/`](examples).

## Install

```bash
pip install .                 # builds and installs _dmrg_qops / _dmrg_mpo + the Python package
pip install ".[scf]"         # add the optional PySCF interface runtime dependencies
```

`pip install .` now runs CMake through `scikit-build-core`, so the same CMake options you would
pass manually still apply through `CMAKE_ARGS`, for example:

```bash
CMAKE_ARGS="-DUSE_CUDA=ON -DDMRG_CUDA_ARCH=native" pip install ".[scf]"
```

This builds the two modules only; the test suite comes with the development build below.

## Running on a cluster

Container recipes for the two production targets are checked in:

| recipe | GPU | notes |
|---|---|---|
| [`dmrg_qops.def`](dmrg_qops.def) | A100 (`sm_80`) | CINECA Leonardo Booster |
| [`dmrg_qops_h100.def`](dmrg_qops_h100.def) | H100 (`sm_90`) | H100 clusters (e.g. 4 GPUs/node) |

```bash
singularity build --fakeroot dmrg_qops.sif dmrg_qops.def   # no GPU needed at build time
# single GPU:
srun singularity exec --nv dmrg_qops.sif python -u driver.py
# multi-GPU / multi-node (hybrid launch — the host MPI places the ranks):
srun --mpi=pmix -n <ranks> singularity exec --nv dmrg_qops.sif python -u driver.py
```

## Local build (development / tests)

Requires a C++20 compiler, CMake ≥ 3.18, OpenBLAS, MPI, (optionally) a CUDA toolkit,
[`uv`](https://docs.astral.sh/uv/) and [`just`](https://github.com/casey/just). The recipes in
the [`justfile`](justfile) are the commands CI runs.

```bash
just build                  # build into build/editable/Release, install gpu-dmrg into .venv
just ctest                  # energy vs Full-CI / the MPO oracle, GPU==CPU checks, the PySCF gates
just ctest -R pyscf_dmrgci  # extra arguments go to ctest
```

`just build` is `uv sync --all-extras`. scikit-build-core configures CMake in
`build/editable/Release`, builds the two modules and the test suite there, and installs the
package into `.venv`, editable: the Python sources are served from the checkout, and the modules
are the copies that build installed. `just ctest` runs the suite in the same tree, so the C++
tests and the Python gates see the same build. The build is isolated and configures from scratch
every time, so pass CMake options on every build. uv rebuilds when a source changed, not when the
environment did, so add `--reinstall-package gpu-dmrg` when an option changes:

```bash
CMAKE_ARGS="-DUSE_CUDA=OFF" just build --reinstall-package gpu-dmrg        # CPU only
CMAKE_ARGS="-DDMRG_CUDA_ARCH=80" just build --reinstall-package gpu-dmrg   # for an A100 (sm_80)
```

For the C++ edit loop, `just build-dev` runs the same build without isolation, in `.venv`
itself: the CMake cache survives, and a change rebuilds in seconds. Rerun one of the two after
each C++ change; `uv run` also rebuilds when a C++ source changed, isolated.

A plain CMake build still works, and is what the container recipes use:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DUSE_CUDA=ON -DDMRG_CUDA_ARCH=native      # USE_CUDA=OFF for a CPU-only build
cmake --build build -j
ctest --test-dir build
```

Keep it to a venv without the package: an editable install's `_dmrg_qops` wins over
`PYTHONPATH`, `QOPS_MODULEPATH` and `module_path`. The test suite puts `python/` on the path by
itself, and the Python package finds `build/` next to `python/`.

A [`.devcontainer/`](.devcontainer) is provided for VS Code / Docker.

Formatting is enforced by the pre-commit hooks in [`prek.toml`](prek.toml) (`clang-format` for
C/C++/CUDA, `ruff` for Python); `prek install` runs them on every commit. The repository-wide
reformat commits are listed in [`.git-blame-ignore-revs`](.git-blame-ignore-revs) — run
`git config blame.ignoreRevsFile .git-blame-ignore-revs` once so `git blame` looks through them.

## Documentation

The rendered documentation site (internal GitHub Pages) is built from [`docs/`](docs)
by CI on every push to `main`; [`docs/api.md`](docs/api.md) is the API reference.

## Layout

| path | contents |
|------|----------|
| `src/`, `include/` | the two engines (`qops` = complementary-operator, `mpo` = oracle) + shared block-sparse core |
| `tests/` | CTest suite (energy vs Full-CI / the MPO oracle, GPU-vs-CPU bit-exactness, RDM/measurement gates, …) |
| `examples/` | PySCF-driven example runs |
| `docs/` | user documentation |
| `dmrg_qops.def`, `dmrg_qops_h100.def` | Singularity/Apptainer container recipes |
| `paper.pdf` | method reference (arXiv:2311.02854) |
