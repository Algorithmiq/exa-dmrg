# gpu-dmrg agent guide

A DMRG solver for quantum-chemistry ground states. `compop` is the block-sparse C++20/CUDA engine and
`src/gpu_dmrg` is the Python package with the PySCF interface. `packages/mpo/` holds an earlier MPO-based
CPU engine as a separate subproject. `README.md` covers the build and the features.

## Writing on GitHub

- Every PR description, issue, review and comment written by an agent starts with this line,
  followed by a blank line:

  ```markdown
  :robot: _AI text below_ :robot:
  ```

  This also holds for text an agent drafts for a person to post unchanged.
- New work on an open PR goes in a new comment. Do not rewrite the description.
- Commits and PR titles: `<type>(<optional scope>): <gitmoji> <description>`. Types: `feat` (minor),
  `fix` (patch), `docs`, `style`, `refactor`, `test`, `chore`; `!` for breaking changes.
  The scope can be related to the part of the code (e.g. `compop`, `pyscf`, `mps_dets`, `python`, `examples`). Example:
  `feat(compop): compare same-direction sweeps for convergence`.
- Agent commits carry `Assisted-by: <harness>:<model>` and no `Co-authored-by`.

## Rules

- C++20, classic return types, `clang-format` with the repository configuration.
- snake_case for functions and variables, CamelCase for classes. Only private data end in `_`, never methods.
- Comments and docstrings are short and plain: say what the code does, add a reason only when it
  is not obvious. Capitals only for acronyms and identifiers. Design rationale goes in the PR or
  the issue.
- Google-style Python docstrings, type hints in the code.
- New engine features go in C++, on the engine's block-sparse form and GPU-aware. Python only
  forwards the call.
- Vendor GPU code (CUDA runtime, cuBLAS, cuSOLVER, NCCL) lives only in `cpp/src/compop/backend/gpu` and
  reaches the libraries through `backend/gpu/port.hpp`; a hook checks this.
- Under MPI, every decision that changes control flow must come out the same on all ranks.
- Run `prek run --from-ref origin/<base> --to-ref HEAD` and the relevant tests before pushing, and
  fix every finding. `lint.yml` runs the same hooks over the PR's commit range.
- API changes go in `docs/content/docs/api.mdx` (written by hand) and, if relevant, the `README.md`.

## Layout

- `cpp/include/compop/<component>/` and `cpp/src/compop/<component>/` hold the engine (`compop`), one
  directory per component (core, util, backend, comm, memory, store, dist, algebra, renorm, heff,
  matvec, solver, decimate, sweep, measure, state, api). `cpp/src/` is also the include root of the
  headers private to the engine. `cpp/src/compop/backend/gpu` holds the GPU implementations,
  `cpp/src/compop/backend/host` what a build without a GPU links instead.
- `packages/mpo/` is the MPO/MPS engine with its own copy of the numerics it needs, built only with
  `-DGPU_DMRG_BUILD_MPO=ON` (ctest label `mpo`).
- `src/gpu_dmrg` is the Python package, `cpp/bindings/module.cpp` its nanobind bindings.
- `cpp/tests/*.cpp` are the C++ tests and `tests/` the pytest files; ctest runs both.
- `docs/` is the documentation site (Fumadocs on Next.js): the pages are MDX files in
  `docs/content/docs`, the figures in `docs/public/figures` with their generators in
  `docs/figures`. `docs/README.md` has the conventions. `examples/` holds the PySCF-driven runs.
- `local/` is ignored and not part of the repository.

## Notes

- On a host without a GPU, ctest still passes: the C++ GPU tests fall back to the CPU path and
  the Python engine tests skip. Test GPU changes on a machine with a device.
- ctest runs each `tests` file as one test. A file that already fails can hide a new
  failure inside it, so compare pytest results, not ctest names.
- An old `.ruff_cache` can let `ruff format` pass locally when CI fails it. Delete it when in doubt.
- Branch names may only use letters, digits, `_`, `/` and `-`; the `no-commit-to-branch` hook
  refuses others.
- The docs build (`npm run build` in `docs/`) starts one worker per core, each with its own heap.
  On a machine with little memory set `DOCS_BUILD_CPUS=1` and cap the Node heap
  (`NODE_OPTIONS=--max-old-space-size=1400`), or let CI build.
