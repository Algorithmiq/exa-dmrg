# gpu-dmrg

A from-scratch **Density Matrix Renormalization Group (DMRG)** solver for quantum-chemistry
ground states, written in C++20 with a CUDA (cuBLAS) backend and a Python (nanobind) interface.

The core engine (`qops`) is a fully **block-sparse, GPU-device-resident** implementation of the
σ = HΨ matvec and the block renormalization. It uses **complementary operators** to keep the
operator count at O(K²) and forms the effective Hamiltonian on the fly (batched cuBLAS GEMMs over
quantum-number sector blocks). A second, MPO / Block2-style engine (`mpo`) is kept as a bit-exact
CPU verification oracle. `paper.pdf` is the method reference (arXiv:2311.02854).

## Features

- Block-sparse throughout — particle-number / spin-z resolved operators and wavefunction; no dense
  4M intermediates.
- GPU-resident matvec + renormalization via batched cuBLAS GEMMs; automatic fallback to a CPU
  block-sparse executor when no GPU is present (that CPU path is also the correctness oracle).
- Out-of-core paging of renormalized blocks to disk for large bond dimensions.
- Python interface (nanobind): drive a full DMRG run from PySCF integrals or an FCIDUMP.

## Build & run on Leonardo (Singularity/Apptainer)

The target HPC is **CINECA Leonardo** (Booster partition, A100 64 GB, `sm_80`). The container recipe
[`dmrg_qops.def`](dmrg_qops.def) builds the `_dmrg_qops` module for `sm_80` and bundles PySCF, so no
toolchain is needed on the compute nodes.

**1. Build the image** (on any host with Singularity/Apptainer + `--fakeroot`; `nvcc`
cross-compiles for `sm_80` without a GPU present):

```bash
singularity build --fakeroot gpu_dmrg.sif dmrg_qops.def
```

**2. Copy** `gpu_dmrg.sif` and your Python driver to Leonardo (e.g. into the project's work/scratch
area), then submit an sbatch job. A minimal driver + batch script:

```bash
#!/bin/bash
#SBATCH --account=<CINECA_project>
#SBATCH --partition=boost_usr_prod      # Leonardo Booster (A100 64 GB)
#SBATCH --nodes=1 --ntasks-per-node=1 --cpus-per-task=8 --gres=gpu:1
#SBATCH --mem=128G --time=24:00:00
set -euo pipefail
export OMP_NUM_THREADS=8
# --nv exposes the GPU driver; python -u + --unbuffered stream the per-sweep summaries live.
srun --unbuffered singularity exec --nv gpu_dmrg.sif python -u run_benzene.py
```

The `.sif` is multi-GB and is **not** committed (see `.gitignore`); rebuild it from `dmrg_qops.def`.

## Local build (development / tests)

Requires a C++20 compiler, CMake ≥ 3.18, Python + [nanobind](https://github.com/wjakob/nanobind),
OpenBLAS, and (optionally) a CUDA toolkit.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DUSE_CUDA=ON -DDMRG_CUDA_ARCH=native      # USE_CUDA=OFF for a CPU-only build
cmake --build build -j
ctest --test-dir build                            # energy vs Full-CI / the MPO oracle, GPU==CPU checks
```

A [`.devcontainer/`](.devcontainer) is provided for VS Code / Docker.

## Usage

```python
import _dmrg_qops as q      # add the build/ directory to PYTHONPATH
# h1e, g2e, ecore: active-space integrals from PySCF; n_elec, two_sz define the target sector.
energy = q.run_dmrg_qops(h1e, g2e, ecore, n_elec, two_sz,
                         max_bond=1000, n_sweeps=5,
                         gpu=True, ooc=True, profiling=1)
# profiling: 0 silent · 1 per-sweep summary (mem/VRAM + timing tree) · 2 + per-bond · 3 + debug
```

See [`examples/`](examples) for complete PySCF-driven runs (N₂, N₃, benzene active spaces).

## Layout

| path | contents |
|------|----------|
| `src/`, `include/` | the two engines (`qops` = complementary-operator, `mpo` = oracle) + shared block-sparse core |
| `tests/` | CTest suite (energy vs Full-CI / the MPO oracle, GPU-vs-CPU bit-exactness, …) |
| `examples/` | PySCF-driven example runs |
| `dmrg_qops.def` | Singularity/Apptainer container recipe (`sm_80`) |
| `paper.pdf` | method reference (arXiv:2311.02854) |
