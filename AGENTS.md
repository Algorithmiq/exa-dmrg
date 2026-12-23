# exa-dmrg agent guide

A DMRG solver for quantum-chemistry ground states. `compop` is the block-sparse C++20/CUDA engine
(`cpp/`), `exa_dmrg` the Python package with the PySCF interface (`src/exa_dmrg`), and the
compiled extension `exa_dmrg._core` joins them. `packages/mpo/` holds an earlier MPO-based CPU
engine as a separate subproject. `README.md` covers the build and the features.

## Maturity level

This project is **user-facing**, one of the maturity levels of the SDLC.
It is software that users run on partner platforms: everything of production-grade, plus
the partner platform requirements, data handling note and support plan in
`docs/content/docs/developer-guide/`. Ruff's security rules (`S`) are on: fix a finding, or
ignore it with `# noqa: S...` and the reason.

## Rules

- C++20, classic return types, `clang-format` with the repository configuration.
- snake_case for functions and variables, CamelCase for classes. Only private data end in `_`,
  never methods.
- Every Python and C++/CUDA file starts with the Apache-2.0 header of
  `.github/license-header.txt`; the `insert-license` hook adds it to a new file.
- Comments and docstrings are short and plain: say what the code does, add a reason only when it
  is not obvious. Capitals only for acronyms and identifiers. Design rationale goes in the PR or
  the issue.
- New engine features go in C++, on the engine's block-sparse form and GPU-aware. Python only
  forwards the call.
- Vendor GPU code (CUDA runtime, cuBLAS, cuSOLVER, NCCL) lives only in
  `cpp/src/compop/backend/gpu` and reaches the libraries through `backend/gpu/port.hpp`; a hook
  checks this.
- Under MPI, every decision that changes control flow must come out the same on all ranks.
- API changes go in `docs/content/docs/api.mdx` (written by hand) and, if relevant, the
  `README.md`.

- Support Python 3.11 to 3.14.
- Type hints on every function. Prefer builtin generics and `collections.abc` (`list[str]`,
  `Sequence[int]`) over `typing` aliases.
- Google-style docstrings without type annotations; types go in the type hints. Explain the
  algorithmic approach where the code implements one, and comment invariants and non-obvious
  choices only. Never narrate the code.
- Style is what ruff enforces with the configuration in `pyproject.toml`; don't restate or
  override it. Among others, every module starts with `from __future__ import annotations`, and
  imports go at the top of the module.
- Log with the standard library's `logging` (`logging.getLogger(__name__)`) instead of `print`,
  so that the application decides what shows and how.
- New behaviour comes with tests, including its edge cases. Keep a test to a few seconds. Mark it
  `@pytest.mark.slow` only when it takes long on the GPU runner and a faster test checks the same
  path on the device: the fast tier of the GPU job leaves it out. A C++ test gets the ctest label
  `slow` (the tag `[slow]` of a Catch2 test case) for the same reason. `docs/content/docs/developer-guide/testing.mdx` has the details.
- **Run `just lint` and the relevant tests (`just test`) before pushing, and fix every
  finding.** `lint.yml` runs the same hooks, so a skipped lint is a red PR. The hooks include
  the ty type checker: `just typecheck` runs it alone, in the project environment. Fix the
  type errors; where ty is wrong, silence the narrowest rule on the line (`# ty: ignore[rule]`)
  with a comment saying why.
- Run commands through the recipes of the `justfile` (`just --list`) rather than calling uv,
  pytest, prek, CMake or the other tools directly: the recipes have the arguments that the project
  agreed on. A command that people run more than once gets a recipe, not a line in the docs.
  The workflows call the same recipes, so CI runs what you run: change a command in the
  `justfile`, not in a workflow.
- Changes to the API or user-facing behaviour (including developer workflows) are reflected in
  `docs/` and, if relevant, the `README.md`.

## Git and PRs

- Commit messages and PR titles: `<type>(<optional scope>): <gitmoji> <description>`, following
  [Conventional Commits](https://www.conventionalcommits.org). The `commit-msg` hook of
  `prek.toml` checks commits (`prek install` sets it up), and a squash merge makes the PR title
  the commit on `main`, so write both the same way. Types: `feat` (minor), `fix` (patch),
  `deprecate`, `perf`, `docs`, `refactor`, `test`, `build`, `ci`, `chore`, `style`; `!` for
  breaking changes. The scope names the part of the project that changes (`deps` for
  dependencies, a part of the code such as `compop`, `pyscf`, `mps_dets`, `examples`, or `ci`).
  Example: `feat(compop): ✨ compare same-direction sweeps for convergence`. Only the first five
  types reach the changelog.
  The PR title is the changelog entry, so write it for the users of the project. A breaking
  change (`!`) or a deprecation needs a `## Migration` section in the PR description (the PR
  template has it), saying what users must change, with a before and after example.
- Agent commits carry `Assisted-by: <harness>:<model>` and no `Co-authored-by`.
- Every PR description, issue, review and comment written by an agent starts with the line
  `:robot: _AI text below_ :robot:`, followed by a blank line. This also holds for text an agent
  drafts for a person to post unchanged.
- New work on an open PR goes in a new comment. Do not rewrite the description.
- Label the pull requests that you open `ai-assisted`: `gh pr create --label ai-assisted`. The
  workflow `labeler.yml` adds the area labels itself.
- Issues have one type label (`bug`, `request` or `idea`; the issue forms add it) and, for a
  bug, a severity (`critical`, `high`, `medium`, `low`), which whoever triages it sets.
  `pitch` marks a shaped proposal. `docs/content/docs/developer-guide/commits-and-labels.mdx`
  has the details.
- Releases belong to the release workflow of release-tools (`release.yml`, started by people
  from the Actions tab, and `deploy.yml` for the publishing): never create a tag, a release or a
  version bump in a commit, and don't edit `CHANGELOG.md`, which the release bot writes. A bug fix
  for the current release gets the `backport` label.
  `docs/content/docs/developer-guide/releasing.mdx` has the details.
- A new dependency whose license is outside the policy fails the `Licenses` workflow (and would
  stop a release). Replace the dependency. Don't add it to `.github/license-exceptions.yml`
  on your own: an exception needs its reason and a reviewer's approval, see
  `docs/content/docs/developer-guide/sbom-and-licenses.mdx`.
- The check `Dependency scan` (an organization ruleset runs it, there is no workflow in this
  project) fails a pull request when a runtime dependency in `uv.lock` has a high, critical
  or unknown-severity vulnerability, whatever the pull request changes. Upgrade the package
  (`uv lock --upgrade-package <name>`). Don't add it to `.github/vulnerability-exceptions.toml`
  on your own: an exception needs its approving issue and a reviewer's approval, see
  `docs/content/docs/developer-guide/dependency-scan.mdx`.

## Layout

- `cpp/include/compop/<component>/` and `cpp/src/compop/<component>/` hold the engine (`compop`),
  one directory per component (core, util, backend, comm, memory, store, dist, algebra, renorm,
  heff, matvec, solver, decimate, sweep, measure, state, api). `cpp/src/` is also the include root
  of the headers private to the engine. `cpp/src/compop/backend/gpu` holds the GPU
  implementations, `cpp/src/compop/backend/host` what a build without a GPU links instead.
  Every directory of `cpp/` has a `CMakeLists.txt` that adds its own files to its target with
  `target_sources` (headers in the file sets `headers` and `private_headers`), and the parent only
  calls `add_subdirectory`: a new file goes in the `CMakeLists.txt` of its directory.
- The compiled extension `exa_dmrg._core` is built by scikit-build-core and CMake from `cpp/`: the
  engine, the nanobind bindings (`cpp/bindings/module.cpp`) and the C++ tests (`cpp/tests`, run
  by ctest, with the multi-rank gates that `tests/mpi_gate.py` launches). A new C++ test is a
  Catch2 test registered with `exa_dmrg_catch_test`; the older ones are plain executables. Its type
  stub, `src/exa_dmrg/_core.pyi`, is generated and committed: after changing `module.cpp`,
  regenerate it (`just stub`), or `lint.yml` fails. `docs/content/docs/developer-guide/cpp.mdx`
  has the details.
- The Python API is `src/exa_dmrg/`, its tests `tests/`, the
  shared fixtures `tests/data/`. The version comes from Git tags through `setuptools-scm`:
  `src/exa_dmrg/_version.py` is generated, never edit it.
- `packages/mpo/` is the MPO/MPS engine with its own copy of the numerics it needs, built only with
  `-DEXA_DMRG_BUILD_MPO=ON` (ctest label `mpo`).
- The release wheels are built by cibuildwheel (`build-dist.yml`) with the settings of the
  `[tool.cibuildwheel]` tables of `pyproject.toml`, not with `CIBW_*` variables in the workflow:
  change them there. Their scripts are in `tools/cibw/`. `EXA_DMRG_WHEEL_VARIANT` picks the
  package: `cpu` (`exa-dmrg`), `cu12` or `cu13` (`exa-dmrg-cu12`, `exa-dmrg-cu13`, which load
  the CUDA libraries from NVIDIA's wheels). Every wheel has one extension per MPI ABI family
  (`_core.mpich`, `_core.openmpi`, built by `cmake/MPIVariants.cmake`), and
  `src/exa_dmrg/_mpi_abi.py` imports the one that matches the MPI library mpi4py finds. The
  engine is in the wheel once, as a shared `libcompop` without MPI that the extensions load. Only
  `cpp/src/compop/comm/mpi_layer.cpp` and `cpp/bindings/comm_mpi.cpp` (through mpi4py's
  `mpi4py/mpi4py.h`) may include `mpi.h`: they are the sources that depend on the MPI family. A
  function of the engine that the bindings call is marked `COMPOP_API` (from
  `compop/util/export.hpp`, which CMake's `GenerateExportHeader` writes into the build tree), or
  the wheels fail to import. A header that both sides include defines no mutable data, such as an
  `inline` function with a `static` local: the extension and `libcompop` would each have a copy.
- `docs/` is the documentation site (Fumadocs on Next.js): the pages are MDX files in
  `docs/content/docs`, the figures in `docs/public/figures` with their generators in
  `docs/figures`. `docs/README.md` has the conventions. The developer guide is the section
  `docs/content/docs/developer-guide/` of the site. `docs/python/` holds Markdown pages that
  GitHub renders. `examples/` holds the PySCF-driven runs.
- `sandbox/` and `local/` are git-ignored scratch space.

## Commands

The `justfile` has the commands that developers and CI run: `just --list` shows the recipes.
`uv` manages the environment.

```bash
just build --all-groups --no-group cu12 --no-group cu13 --all-extras  # `uv sync` with these arguments
just test -m "not slow"  # as the GPU job's fast tier; drop -m for the whole suite
just lint  # every prek hook on all files
just typecheck  # ty alone
just fmt  # the safe fixes of ruff check, then ruff format
just test-cpp  # the C++ tests in the extension's build tree, after `EXA_DMRG_BUILD_TESTS=ON just build`
just test-cpp-debug  # the C++ library and its tests in Debug, without Python
# regenerate the type stub after changing module.cpp, and format it
just stub
just clang-tidy [files]  # the pinned clang-tidy (tools/clang_tidy.py), on the files given or on every source
just asan-ubsan  # Linux: the C++ and Python tests with ASan and UBSan (asan-ubsan-cpp, asan-ubsan-python: one of them; `just tsan` is for TSan)
just docs  # build the documentation site (npm, in docs/); `just serve-docs` serves it
```

The recipes run the tools in the current environment (`uv run --no-sync`): run `just build` first,
and again when `uv.lock` changes. `just build` installs every dependency group (`default-groups` in
`pyproject.toml`); a workflow that runs `uv sync` or `just build` names the groups it needs.

## Notes

- Workflows start with `permissions: {}`: each job lists what it needs. Third-party actions are pinned
  to a commit SHA with the version in a comment (`uses: owner/repo@<sha>  # v1.2.3`), which Dependabot
  keeps updated. `zizmor` checks both in prek. The workflows and actions of release-tools are the
  exception: they are pinned by tag (`.github/zizmor.yml` says why), and Dependabot moves every
  reference to the same tag in one pull request.
- `actionlint` lints the workflows in prek, and runs `shellcheck` on their `run:` blocks. A runner
  label it doesn't know (a self-hosted runner, or a GitHub-hosted one newer than actionlint) goes
  in `.github/actionlint.yaml`.
- `test.yml` runs a fast tier of the tests on pull requests. The full tier runs in the merge queue and by hand: `gh workflow run test.yml --ref <branch> -f tier=full`. The slow jobs (the analyses of `qa.yml`, the wheels) run only on pull requests based on `main` or a `release/` branch, and the coverage only on `main`. The GPU tests run on a pull request that changes the engine's code (`cpp/`, the CMake files), is based on a `release/` branch or carries the label `run-gpu` (never on a draft); the merge queue runs them in full. `docs/content/docs/developer-guide/testing.mdx` has the tiers and the table of what runs where.
- Never write a token, API key or password in the code, a notebook or a test, and don't
  paste one into a prompt: read it from the environment. The `gitleaks` hook and the `lint`
  check scan for secrets (`.gitleaks.toml`). If one finds something, revoke the secret
  first; a false positive gets `# gitleaks:allow` on its line or an entry in
  `.gitleaksignore`. `docs/content/docs/developer-guide/secrets.mdx` has the details.
- `flake.nix` is a Nix development shell for people who use Nix (`nix develop`, or direnv
  with `.envrc`), an alternative to the DevContainer: it provides Python, uv, git, gh and just, and
  uv installs the rest. `flake.lock` pins nixpkgs, and Dependabot updates it: don't edit it
  by hand, use `nix flake update`. `nix fmt` formats the Nix files, and `nix flake check`
  builds the shell; the Nix workflow does both on the pull requests that change them.
  `docs/content/docs/developer-guide/nix.mdx` has the details.
- Dependencies are locked in `uv.lock`: add them with `uv add` (or edit `pyproject.toml` and run
  `uv lock`), and commit the lockfile.
- Every compiled component keeps frame pointers (PEP 831). `CMakeLists.txt` includes
  `cmake/CompilerFlags.cmake` before any target: keep that order, and don't set `CMAKE_CXX_FLAGS`
  in a way that drops the flags. Every target of the project calls
  `exa_dmrg_configure_target()`, which adds the warnings. They aren't errors yet, not even in the presets: the engine has many.
- `cmake/BuildTypeFlags.cmake` sets the defaults of the build-type flags as `CMAKE_CXX_FLAGS_<TYPE>_INIT`, so
  that `-DCMAKE_CXX_FLAGS_<TYPE>` overrides them. Don't `set` the variable itself.
- The extension is built in nanobind's split mode: `nanobind-backend` is a runtime dependency
  without an upper bound, and `wheel.py-api` in `pyproject.toml` is the abi3 version of the oldest
  Python.
- `uv sync` rebuilds the extension when a C++ or CMake file changes. After a change of compiler or
  flags, add `--reinstall-package exa_dmrg`. The C++ standard is `CMAKE_CXX_STANDARD` in
  `CMakeLists.txt` (the answer `cxx_standard`).
- `ruff` and `ty` are pinned in `pyproject.toml` and, at the same version, in their hook in
  `prek.toml`. Don't bump one without the other: the `update-tools` workflow opens a monthly
  pull request that moves both. It opens another one for the `rev` of the other hooks of
  `prek.toml`; Dependabot doesn't read that file yet.
- On a host without a GPU, the C++ tests fall back to the CPU path and the Python engine tests
  skip. Test GPU changes on a machine with a device. The multi-rank gates skip when `mpiexec`
  doesn't work, which is the case of Nix's Open MPI on macOS.
- An old `.ruff_cache` can let `ruff format` pass locally when CI fails it. Delete it when in doubt.
- Branch names may only use letters, digits, `_`, `/` and `-`; the `no-commit-to-branch` hook
  refuses others.
- The docs build (`npm run build` in `docs/`) starts one worker per core, each with its own heap.
  On a machine with little memory set `DOCS_BUILD_CPUS=1` and cap the Node heap
  (`NODE_OPTIONS=--max-old-space-size=1400`), or let CI build.
