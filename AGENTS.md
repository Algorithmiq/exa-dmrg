# gpu-dmrg agent guide

A DMRG solver for quantum-chemistry ground states. `qops` is the block-sparse C++20/CUDA engine,
`mpo` is a CPU engine kept as a verification oracle, and `python/gpu_dmrg` is the Python package
with the PySCF interface. `README.md` covers the build and the features.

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
  The scope can be related to the part of the code (e.g. `qops`, `pyscf`, `mps_dets`, `python`, `examples`). Example:
  `feat(qops): compare same-direction sweeps for convergence`.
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
- Under MPI, every decision that changes control flow must come out the same on all ranks.
- Run `prek run --from-ref origin/<base> --to-ref HEAD` and the relevant tests before pushing, and
  fix every finding. `lint.yml` runs the same hooks over the PR's commit range.
- API changes go in `docs/api.md` (written by hand) and, if relevant, the `README.md`.

## Layout

- `src/` and `include/` hold the shared block-sparse core (`common`) and the two engines (`qops`,
  `mpo`).
- `python/gpu_dmrg` is the Python package.
- `tests/*.cpp` are the C++ tests and `tests/python` the pytest files; ctest runs both.
- `docs/` is the Quarto site, `examples/` the PySCF-driven runs.
- `local/` is ignored and not part of the repository.

## Commands

The recipes in the `justfile` are what CI runs.

```bash
just build        # uv sync: build into build/editable/Release, install gpu-dmrg into .venv, editable
just build-dev    # the same without build isolation, so a C++ change rebuilds incrementally
just ctest        # the ctest suite in that tree; extra arguments go to ctest
```

## Notes

- On a host without a GPU, ctest still passes: the C++ GPU tests fall back to the CPU path and
  the Python engine tests skip. Test GPU changes on a machine with a device.
- ctest runs each `tests/python` file as one test. A file that already fails can hide a new
  failure inside it, so compare pytest results, not ctest names.
- An old `.ruff_cache` can let `ruff format` pass locally when CI fails it. Delete it when in doubt.
- Branch names may only use letters, digits, `_`, `/` and `-`; the `no-commit-to-branch` hook
  refuses others.
