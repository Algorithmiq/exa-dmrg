# exa-dmrg

[![Documentation](https://github.com/Algorithmiq/exa-dmrg/actions/workflows/docpages.yml/badge.svg)](https://docs.exa-dmrg.algorithmiq.tech)
[![Test exa-dmrg](https://github.com/Algorithmiq/exa-dmrg/actions/workflows/test.yml/badge.svg)](https://github.com/Algorithmiq/exa-dmrg/actions/workflows/test.yml)

[![Quality gate](https://sonarcloud.io/api/project_badges/quality_gate?project=Algorithmiq_exa-dmrg&token=4639fc1ce1c87d33bf3da90eaa516f2ee77dabb0)](https://sonarcloud.io/summary/new_code?id=Algorithmiq_exa-dmrg)
[![Coverage](https://codecov.io/gh/Algorithmiq/exa-dmrg/graph/badge.svg)](https://codecov.io/gh/Algorithmiq/exa-dmrg)

[![Copier](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-grayscale-inverted-border-orange.json)](https://github.com/copier-org/copier)

A from-scratch **Density Matrix Renormalization Group (DMRG)** solver for quantum-chemistry
ground states, written in C++20 with a CUDA (cuBLAS) backend and a Python (nanobind) interface.

The core engine (`compop`) is a fully **block-sparse, GPU-device-resident** implementation of the
σ = HΨ matvec and the block renormalization. It uses **complementary operators** to keep the
operator count at O(K²) and forms the effective Hamiltonian on the fly (batched cuBLAS GEMMs over
quantum-number sector blocks). An earlier MPO / Block2-style CPU engine lives in [`packages/mpo/`](packages/mpo), built
only with `-DEXA_DMRG_BUILD_MPO=ON`, which `EXA_DMRG_BUILD_TESTS=ON just build` and `just test-cpp-debug` set to test it.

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
- **Several roots**: up to 10 roots of one sector in one state-averaged run, with weights, the
  root energies and per-root or averaged RDMs.
- **PySCF interface**: `DMRGCI` is a drop-in FCI solver for `CASCI` / `CASSCF` / `UCASCI` /
  `UCASSCF`, with state averaging, orbital reordering, a CI starting guess, a noise schedule and
  MPI runs.
- **The MPS outside the engine**: `Mps` exports the converged state, saves and loads it as a
  block-sparse file, computes overlaps in the engine and converts to quimb. Its leading
  determinants are found by an exact search, on the host, on a GPU or over MPI ranks.
- **Checkpoints**: a run longer than one job saves its isometries after every sweep half and
  continues from them.

## Quick start (Python)

```python
# pip install exa-dmrg (or exa-dmrg-cu12, exa-dmrg-cu13 for NVIDIA GPUs)
from exa_dmrg import Dmrg

# h1e, g2e, ecore: active-space integrals (PySCF, chemist notation);
# n_elec, two_sz define the target (N, 2Sz) sector.
drv = Dmrg(h1e, g2e, ecore, n_elec, two_sz, gpu=True, ooc=True, n_threads=8)
energy, dw = drv.compute(max_bond=1000, n_sweeps=10, e_conv=1e-7)

s2 = drv.measure_s2()  # measurements run against the retained MPS
dm1a, dm1b = drv.make_rdm1()
e2, dw2 = drv.project(max_bond=500, n_sweeps=4)  # extrapolation ladder step
drv.cleanup()
```

As the FCI solver of a PySCF CASSCF:

```python
from exa_dmrg import DMRGSCF

mc = DMRGSCF(mf, 8, 8, max_bond=1000).run()  # mf: a converged pyscf mean field
mps = mc.export_state()  # the converged state as an Mps
```

The complete API — the UHF constructor, every method, `Mps`, and the full engine-gate table — is
documented in [`docs/content/docs/api.mdx`](docs/content/docs/api.mdx), the PySCF solver in
[`docs/content/docs/pyscf.mdx`](docs/content/docs/pyscf.mdx). Runnable PySCF-driven examples live
in [`examples/`](examples).

## Running on a cluster

Container recipes for the two production targets are checked in:

| recipe | GPU | notes |
|---|---|---|
| [`exa_dmrg.def`](exa_dmrg.def) | A100 (`sm_80`) | CINECA Leonardo Booster |
| [`exa_dmrg_h100.def`](exa_dmrg_h100.def) | H100 (`sm_90`) | H100 clusters (e.g. 4 GPUs/node) |

```bash
singularity build --fakeroot --build-arg VERSION="$(uvx setuptools-scm)" exa_dmrg.sif exa_dmrg.def   # no GPU needed
# single GPU:
srun singularity exec --nv exa_dmrg.sif python -u driver.py
# multi-GPU / multi-node (hybrid launch — the host MPI places the ranks; -m mpi4py aborts every
# rank when one raises instead of leaving the others waiting):
srun --mpi=pmix -n <ranks> singularity exec --nv exa_dmrg.sif python -u -m mpi4py driver.py
```

## Documentation

The documentation, a chaptered *Theory & Implementation* guide that ties the DMRG theory to the
engine's data structures and functions, the PySCF interface, the Python API reference and worked
examples, is a [Fumadocs] site in
[`docs/`](docs/), published [here][at this link] on every push to `main`.
[`docs/content/docs/api.mdx`](docs/content/docs/api.mdx) is the API reference, and
[`docs/README.md`](docs/README.md) describes how the site is written and built (`just docs`,
`just serve-docs`). On a pull request, `docpages.yml` builds the site when `docs/` or the
workflow changes.

This is a **user-facing** project, one of the maturity levels of the SDLC (see
[the SDLC page on Notion]).
It is software that users run on partner platforms: everything of production-grade, plus
the [partner platform requirements](https://docs.exa-dmrg.algorithmiq.tech/developer-guide/partner-platform-requirements),
the [data handling note](https://docs.exa-dmrg.algorithmiq.tech/developer-guide/data-handling-note) and the
[support plan](https://docs.exa-dmrg.algorithmiq.tech/developer-guide/support-plan).
The level is also the `maturity-level` property of the GitHub repository, which only
organization owners can change and the `lint` check verifies. See
[the maturity levels of muoturi].

## Setting up the development environment

The code has a [DevContainer] configuration that will get you up and running
with all dependencies installed and configured, including sane defaults for the
editor.

You will need:

1. A working [Docker] installation:
   - For macOS and Windows, install [Docker Desktop](https://docs.docker.com/get-docker/)
   - For Linux, install [Docker Engine](https://docs.docker.com/engine/install/#server) following the instructions for your specific distro.
2. The [Visual Studio Code] editor. A recent version is recommended, _e.g._ >=1.78
3. The VSCode [DevContainers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers).
4. The [GitHub CLI] tool.

You can clone the repository with:

```
gh repo clone Algorithmiq/exa-dmrg
```

We recommend using a Git credential manager, such as [GitHub CLI], configured to
use HTTPS as protocol for Git operations.

Once the code is locally available, you can open its containing folder in
[Visual Studio Code]. The editor will then set up the [DevContainer] for you.
The first time you open the folder the startup will take a few minutes. Once the
process is done, you will have _all_ project dependencies installed, including
`prek` hooks.
[Visual Studio Code] will be already configured with all the extensions helpful for Python development.

> [!TIP]
> The order in which Visual Studio Code loads the extensions in the
> DevContainer is non-deterministic.  You might have to execute the *Reload Window*
> command to get everything to work as expected after a fresh build of the container.

## Working without the DevContainer

We use [uv] to manage environments and dependencies: install it following
[these instructions](https://docs.astral.sh/uv/getting-started/installation/).

`uv sync` compiles the C++ extension in `cpp/`. You need a C++20 compiler (on macOS, the Xcode
command line tools: `xcode-select --install`), MPI, OpenBLAS and OpenMP (`tools/packages/apt.txt`
and `tools/packages/brew.txt` list the packages), and a CUDA toolkit for the GPU backend. Without
one, or with `SKBUILD_CMAKE_DEFINE=EXA_DMRG_USE_CUDA=OFF`, the engine builds its CPU path only. The build
gets CMake and Ninja from PyPI; to run the C++ tests without Python (`just test-cpp-debug`), install
them. See [the C++ extension](https://docs.exa-dmrg.algorithmiq.tech/developer-guide/cpp) in the developer
guide for the toolchains, the tests and the type stub.

Then create the environment from the lockfile, and install the `prek` hooks:

```
uv sync --all-groups --no-group cu12 --no-group cu13 --all-extras
uv run prek install --prepare-hooks
```

The `justfile` has the commands that developers and CI run, such as `just test`, `just lint`
and `just typecheck`. `just --list` shows all the recipes and what each one does. [just] is in the
DevContainer and the Nix shell; elsewhere, install it (see its
[packages](https://just.systems/man/en/packages.html)), or run `uvx --from rust-just just <recipe>`.
The recipes run in the environment above.

Run other commands in the environment with `uv run`, _e.g._ `uv run python script.py`, or activate
it with `source .venv/bin/activate`. Add dependencies with `uv add <package>`;
upgrade them with `uv lock --upgrade-package <package>`, or all of them with
`uv lock --upgrade`, then run `uv sync` again.

The `prek` hooks lint and format the code when you commit. Run them on every file with
`just lint`. They include the [ty] type checker, which reads the
imports from the environment created above: `just typecheck` runs it alone. The
`gitleaks` hook stops a commit that contains a secret, and the `lint` check scans the
commits of a pull request: see
[Scanning for secrets](https://docs.exa-dmrg.algorithmiq.tech/developer-guide/secrets). The `commit-msg` hook
rejects a commit message that doesn't follow [Conventional Commits]
(`feat: add the parser`, `fix(io): close the file`); the labels of issues and pull requests
are in [Commits and labels](https://docs.exa-dmrg.algorithmiq.tech/developer-guide/commits-and-labels).

The repository-wide reformat commits are listed in [`.git-blame-ignore-revs`](.git-blame-ignore-revs):
run `git config blame.ignoreRevsFile .git-blame-ignore-revs` once so that `git blame` looks
through them.

## Working with Nix

If you use [Nix], the DevContainer isn't needed: the flake of the project (`flake.nix`) has
a development shell with [uv], Python 3.14, `git`, `gh` and `just`, CMake, the C++ tools, MPI,
OpenBLAS and OpenMP (no CUDA). Enter it,
and set up the environment as above:

```
nix develop
uv sync --all-groups --no-group cu12 --no-group cu13 --all-extras
uv run prek install --prepare-hooks
```

With [direnv] and [nix-direnv], `direnv allow` enters the shell whenever you `cd` into the
project: `.envrc` does nothing without direnv. `flake.lock` pins nixpkgs: commit it, and
create it with `nix flake lock` if `copier` couldn't. See
[Nix development shell](https://docs.exa-dmrg.algorithmiq.tech/developer-guide/nix).

## Releases

Releases are made with [release-tools], the organization's release process: start one from
**Actions → Release → Run workflow** on `main`, never in the GitHub UI. The release bot
tags it, writes the notes and the [changelog](CHANGELOG.md), and the tag runs the workflow
that publishes the packages on GitHub and PyPI. The title of a pull request becomes its
changelog entry, and a fix for the current release gets the `backport` label. See
[Releasing](https://docs.exa-dmrg.algorithmiq.tech/developer-guide/releasing).

Each release has the SBOM of its runtime dependencies attached, and a license outside the
policy stops it: pull requests that change the dependencies run the same check. See
[SBOM and license check](https://docs.exa-dmrg.algorithmiq.tech/developer-guide/sbom-and-licenses).

## Dependency scan

Every pull request runs the dependency scan, which blocks the merge when a runtime
dependency in `uv.lock` has a known high or critical vulnerability. See
[Dependency scan](https://docs.exa-dmrg.algorithmiq.tech/developer-guide/dependency-scan).

## Layout

| path | contents |
|------|----------|
| `cpp/include/compop/`, `cpp/src/compop/` | the complementary-operator engine (`compop`), one directory per component |
| `packages/mpo/` | the MPO/MPS CPU engine, a separate subproject (`-DEXA_DMRG_BUILD_MPO=ON`) |
| `cpp/tests/` | C++ CTest suite (energy vs Full-CI, GPU-vs-CPU bit-exactness, RDM/measurement gates, …) |
| `tests/` | the pytest suite of the Python package and the multi-rank gates |
| `src/exa_dmrg/` | the Python package with the PySCF interface |
| `examples/` | PySCF-driven example runs |
| `docs/` | user documentation |
| `exa_dmrg.def`, `exa_dmrg_h100.def` | Singularity/Apptainer container recipes |
| `cpp/bindings/` | the nanobind bindings of the extension `exa_dmrg._core` |
| `docs/content/docs/developer-guide/` | the [developer guide](https://docs.exa-dmrg.algorithmiq.tech/developer-guide): how the project is developed, tested and released |

## License

`exa-dmrg` is released under the [Apache License 2.0](LICENSE). Contributions are welcome under the
terms of [CONTRIBUTING.md](CONTRIBUTING.md), which include signing the [CLA](CLA.md).

[DevContainer]: https://containers.dev/
[Docker]: https://docs.docker.com/get-docker/
[Visual Studio Code]: https://code.visualstudio.com/
[GitHub CLI]: https://cli.github.com/
[uv]: https://docs.astral.sh/uv/
[just]: https://just.systems
[Nix]: https://nixos.org
[direnv]: https://direnv.net
[nix-direnv]: https://github.com/nix-community/nix-direnv
[ty]: https://docs.astral.sh/ty/
[Conventional Commits]: https://www.conventionalcommits.org
[the SDLC page on Notion]: https://app.notion.com/p/3e9311f67e108173a397fb25d887ff4f
[release-tools]: https://github.com/Algorithmiq/release-tools#readme
[the maturity levels of muoturi]: https://github.com/Algorithmiq/muoturi/blob/main/docs/maturity-levels.md
[Fumadocs]: https://fumadocs.dev
[at this link]: https://docs.exa-dmrg.algorithmiq.tech
