# Changelog

All notable changes to this project are listed here.

## 0.1.0 (2026-12-23)

### Breaking changes

- Adopt the muoturi template, wheels for any MPI and CUDA 12/13 ([#97](https://github.com/Algorithmiq/exa-dmrg/pull/97))

  For users who build from source:
  - **The extension is now built as part of the package.** It used to be a top-level `_compop` found through `PYTHONPATH` or `COMPOP_MODULEPATH`; it is now `gpu_dmrg._core`. `python/pyproject.toml` is gone.

    Before:
    ```bash
    cmake -S . -B build && cmake --build build
    export COMPOP_MODULEPATH=$PWD/build
    pip install ./python
    ```
    After:
    ```bash
    pip install .  # or: uv sync
    ```
  - **`DMRGCI.module_path` and `COMPOP_MODULEPATH` are ignored.** Setting either emits a `FutureWarning`.
  - **Python 3.11 or newer.** `main` allowed 3.10; the package now imports `typing.Self` at run time.

    Before:
    ```bash
    python3.10 -m pip install .
    ```
    After:
    ```bash
    python3.11 -m pip install .  # or any of 3.11 to 3.14
    ```
  - **The C++ code moved**, to `cpp/include/compop` and `cpp/src/compop`, and the C++ tests to `cpp/tests`. Run the C++ tests with `just test-cpp`.

  For users of the wheels: install an MPI library next to the package, either `pip install mpich` (or `openmpi`), or the system's MPI with mpi4py.

- Size CUDA build jobs by memory, check the GPU's architecture ([#122](https://github.com/Algorithmiq/exa-dmrg/pull/122))

  The CMake options of a source build now have the project's prefix: `DMRG_CUDA_ARCH` is `GPU_DMRG_CUDA_ARCH`, and `USE_CUDA` is `GPU_DMRG_USE_CUDA`. CMake ignores the old names with only a warning ("Manually-specified variables were not used by the project"), so a build that still sets them compiles for the GPU of the build machine (`native`), and `USE_CUDA=OFF` no longer turns the GPU backend off. Rename them in build commands, scripts and container recipes. The wheels are not affected.

  Before:

  ```bash
  pip install . -Ccmake.define.DMRG_CUDA_ARCH=80 -Ccmake.define.GPU_DMRG_REQUIRE_CUDA=ON
  SKBUILD_CMAKE_DEFINE="USE_CUDA=OFF" uv sync
  ```

  After:

  ```bash
  pip install . -Ccmake.define.GPU_DMRG_CUDA_ARCH=80 -Ccmake.define.GPU_DMRG_REQUIRE_CUDA=ON
  SKBUILD_CMAKE_DEFINE="GPU_DMRG_USE_CUDA=OFF" uv sync
  ```

- Rename the project to exa-dmrg ([#141](https://github.com/Algorithmiq/exa-dmrg/pull/141))

  Install and import the new names. The variables keep their meaning.

  | Before | After |
  |---|---|
  | `pip install gpu-dmrg` (`-cu12`, `-cu13`) | `pip install exa-dmrg` (`-cu12`, `-cu13`) |
  | `import gpu_dmrg`, `from gpu_dmrg import DMRGCI` | `import exa_dmrg`, `from exa_dmrg import DMRGCI` |
  | `import gpu_dmrg_scf` | `import exa_dmrg.scf` |
  | `GPU_DMRG_*` (CMake options, environment variables) | `EXA_DMRG_*` |
  | `DMRGCI.module_path`, `COMPOP_MODULEPATH` | remove them: they were ignored already |

  ```python
  # before
  import gpu_dmrg_scf
  mc.fcisolver = gpu_dmrg_scf.DMRGCI(mol)
  # after
  from exa_dmrg import DMRGCI
  mc.fcisolver = DMRGCI(mol)
  ```

  An MPS saved under the old name (format `gpu-dmrg.mps`) doesn't load: save it again.

### Features

- Say why a wheel can't load its engine, warn on an old MPI ([#105](https://github.com/Algorithmiq/exa-dmrg/pull/105))
- Publish exa-dmrg, exa-dmrg-cu12 and exa-dmrg-cu13 on PyPI ([#142](https://github.com/Algorithmiq/exa-dmrg/pull/142))

### Fixes

- **compop:** Make the Fiedler order independent of the LAPACK build ([#206](https://github.com/Algorithmiq/exa-dmrg/pull/206))
- **pyscf:** DMRGSCF sets the scale_restoration that UCASSCF lacks ([#205](https://github.com/Algorithmiq/exa-dmrg/pull/205))
- **compop:** Link libdl so the C++ tests build on glibc older than 2.34 ([#201](https://github.com/Algorithmiq/exa-dmrg/pull/201))
- **pyscf:** The reseed probes skip the run's own warm-up seed ([#204](https://github.com/Algorithmiq/exa-dmrg/pull/204))
- **mpi:** Ask mpi4py for MPI_THREAD_FUNNELED ([#207](https://github.com/Algorithmiq/exa-dmrg/pull/207))

  Code that calls MPI from several threads of a rank and relied on mpi4py's default `MPI_THREAD_MULTIPLE` must now ask for it:

  ```bash
  # before: nothing to set
  # after
  export MPI4PY_RC_THREAD_LEVEL=multiple
  ```

  or set `mpi4py.rc.thread_level = "multiple"` before `import exa_dmrg`.

- **compop:** Leave BLAS at one thread after the RDMs on the host ([#229](https://github.com/Algorithmiq/exa-dmrg/pull/229))
- **wheels:** Bundle the OpenMP build of OpenBLAS in the Linux wheels ([#237](https://github.com/Algorithmiq/exa-dmrg/pull/237))
- Wait for the async save before the warm-up and the sweep rewrite a block ([#238](https://github.com/Algorithmiq/exa-dmrg/pull/238))
- **compop:** P/Q column path spreads a large entry evenly ([#241](https://github.com/Algorithmiq/exa-dmrg/pull/241))

### Documentation

- The performance page shows the scaling of every series ([#137](https://github.com/Algorithmiq/exa-dmrg/pull/137))
