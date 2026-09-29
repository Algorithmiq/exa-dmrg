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
  The scope can be related to the part of the code, e.g. `qops`, `pyscf`, `mps_dets`, `python`, `examples`
- Agent commits carry `Assisted-by: <harness>:<model>` and no `Co-authored-by`.
