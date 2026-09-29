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
- Commit subjects and PR titles: `<area>: <description>`, lowercase, in plain words. The area is a
  part of the code (`qops`, `pyscf`, `mps_dets`, `python`, `examples`) or a type (`feat`, `fix`,
  `docs`, `test`, `ci`, `build`, `lint`, `chore`). Example:
  `qops: compare same-direction sweeps for convergence`.
- Agent commits end with the harness's co-author trailer, e.g.
  `Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>`.
