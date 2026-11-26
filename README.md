# gpu-dmrg

A from-scratch **Density Matrix Renormalization Group (DMRG)** solver for quantum-chemistry
ground states, written in C++20 with a CUDA (cuBLAS) backend and a Python (nanobind) interface.

The core engine (`compop`) is a fully **block-sparse, GPU-device-resident** implementation of the
σ = HΨ matvec and the block renormalization. It uses **complementary operators** to keep the
operator count at O(K²) and forms the effective Hamiltonian on the fly (batched cuBLAS GEMMs over
quantum-number sector blocks). An earlier MPO / Block2-style CPU engine lives in [`packages/mpo/`](packages/mpo), built
only with `-DGPU_DMRG_BUILD_MPO=ON`.

## Documentation

The full documentation — a chaptered *Theory & Implementation* guide that ties the DMRG
theory to the engine's data structures and functions, plus the Python API reference — lives
in [`docs/`](docs/) and is published as an internal wiki via GitHub Pages on every push to
`main` ([open the latest deployment](../../deployments/github-pages)).

## Features

- Block-sparse throughout — particle-number / spin-z resolved operators and wavefunction; no dense
  4M intermediates. RHF and UHF (spin-unrestricted) integrals. **SU(2) spin adaptation**
  (`sym="su2"`) on the same engine paths, with the bond dimension counted in multiplets.
- GPU-resident matvec + renormalization via batched cuBLAS GEMMs (each matvec stage launched as a
  CUDA graph), complementary operators formed on the device, decimation eigensolves of large
  sectors on the device; **bit-deterministic run-to-run**; automatic fallback to a CPU
  block-sparse executor when no GPU is present (that CPU path is also the correctness oracle).
- **MPI operator parallelism** (one GPU per rank, single- and multi-node) with NCCL / CUDA-aware
  collectives when available: a balanced owner map of the pair operators, the work of the
  complementary S operators split over the ranks by cost, and an optional **2D grid** of ranks
  (rows within a node) for the U(1) mode; a 1-rank run is the serial engine, bit-identically.
- **Out-of-core paging** of renormalized blocks to disk, plus an **A/B host-offload** that keeps
  the dominant operator families out of host RAM at high bond dimension, and a per-bond
  **memory plan** that picks what fits on the device and forecasts the next sweep.
- Profiling at four levels (time, memory and load per rank and per step), and a GEMM dump of a
  bond's matvec that `compop_gemm_replay` replays on one GPU.
- **Session API**: `compute()` retains the converged MPS; measurements run on demand —
  ⟨S²⟩ (incl. the physical UHF convention), spin-resolved 1-/2-RDMs, orbital entropies,
  mutual information, discarded weight — and `project()` re-decimates the retained state to a
  different bond dimension (the bond-dimension–extrapolation workflow).

## Quick start (Python)

```python
from gpu_dmrg import Dmrg      # pip install -e python/

# h1e, g2e, ecore: active-space integrals (PySCF, chemist notation);
# n_elec, two_sz define the target (N, 2Sz) sector.
drv = Dmrg(h1e, g2e, ecore, n_elec, two_sz, gpu=True, ooc=True, n_threads=8)
energy, dw = drv.compute(max_bond=1000, n_sweeps=10, e_conv=1e-7)

s2 = drv.measure_s2()                      # measurements run against the retained MPS
dm1a, dm1b = drv.make_rdm1()
e2, dw2 = drv.project(max_bond=500, n_sweeps=4)   # extrapolation ladder step
drv.cleanup()
```

The complete API — the UHF constructor, every method, and the full engine-gate table — is
documented in [`docs/content/docs/api.mdx`](docs/content/docs/api.mdx). Complete PySCF-driven runs (N₂, N₃, benzene active
spaces) live in [`examples/`](examples).

## Running on a cluster

Container recipes for the two production targets are checked in:

| recipe | GPU | notes |
|---|---|---|
| [`gpu_dmrg.def`](gpu_dmrg.def) | A100 (`sm_80`) | CINECA Leonardo Booster |
| [`gpu_dmrg_h100.def`](gpu_dmrg_h100.def) | H100 (`sm_90`) | H100 clusters (e.g. 4 GPUs/node) |

```bash
singularity build --fakeroot gpu_dmrg.sif gpu_dmrg.def   # no GPU needed at build time
# single GPU:
srun singularity exec --nv gpu_dmrg.sif python -u driver.py
# multi-GPU / multi-node (hybrid launch — the host MPI places the ranks; -m mpi4py aborts every
# rank when one raises instead of leaving the others waiting):
srun --mpi=pmix -n <ranks> singularity exec --nv gpu_dmrg.sif python -u -m mpi4py driver.py
```

## Local build (development / tests)

Requires a C++20 compiler, CMake ≥ 3.18, Python + [nanobind](https://github.com/wjakob/nanobind),
OpenBLAS, and (optionally) a CUDA toolkit.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DUSE_CUDA=ON -DDMRG_CUDA_ARCH=native      # USE_CUDA=OFF for a CPU-only build
cmake --build build -j
ctest --test-dir build                            # energy vs Full-CI, GPU==CPU checks
ctest --test-dir build -LE long                   # without the long cases (what CI runs)
```

A [`.devcontainer/`](.devcontainer) is provided for VS Code / Docker.

Formatting is enforced by the pre-commit hooks in [`prek.toml`](prek.toml) (`clang-format` for
C/C++/CUDA, `ruff` for Python); `prek install` runs them on every commit. The repository-wide
reformat commits are listed in [`.git-blame-ignore-revs`](.git-blame-ignore-revs) — run
`git config blame.ignoreRevsFile .git-blame-ignore-revs` once so `git blame` looks through them.

## Documentation

The rendered documentation site (internal GitHub Pages) is built from [`docs/`](docs)
by CI on every push to `main`. [`docs/content/docs/api.mdx`](docs/content/docs/api.mdx) is the
API reference, and [`docs/README.md`](docs/README.md) describes how the site is written and built.

## Layout

| path | contents |
|------|----------|
| `cpp/include/compop/`, `cpp/src/compop/` | the complementary-operator engine (`compop`), one directory per component |
| `packages/mpo/` | the MPO/MPS CPU engine, a separate subproject (`-DGPU_DMRG_BUILD_MPO=ON`) |
| `cpp/tests/` | C++ CTest suite (energy vs Full-CI, GPU-vs-CPU bit-exactness, RDM/measurement gates, …) |
| `tests/` | the pytest suite of the Python package and the multi-rank gates |
| `src/gpu_dmrg/` | the Python package with the PySCF interface |
| `examples/` | PySCF-driven example runs |
| `docs/` | user documentation |
| `gpu_dmrg.def`, `gpu_dmrg_h100.def` | Singularity/Apptainer container recipes |
