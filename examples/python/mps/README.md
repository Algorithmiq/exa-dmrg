# MPS storage examples

Short, one idea each, all on the same cell — H2O/STO-3G with every orbital active, so pyscf's own
CISD and FCI are available as independent references.

They import `gpu_dmrg.state` directly, so they run in the project environment (`just build`
first, or `pip install .` from the checkout):

```bash
uv run python examples/python/mps/00-save_and_load.py
```

| | | needs a GPU |
|---|---|---|
| `00-save_and_load.py` | build an MPS from a CISD wavefunction, write it, read it back | |
| `01-inspect_a_file.py` | what is in a file: bonds, quantum numbers, how full the blocks are | |
| `02-state_or_isometries.py` | **a state and a basis are both MPS**; only one is a wavefunction | |
| `03-truncation_cost.py` | what truncation costs: discarded weight, file size, energy | |
| `04-guess_from_determinants.py` | a guess written by hand, and the one constraint on it | |
| `05-start_a_run_from_a_file.py` | start a fresh run from a stored MPS, against a cold start | yes |
| `06-export_the_engine_state.py` | take the engine's converged state out and measure it | yes |
| `07-hand_it_to_quimb.py` | the MPS as a quimb network of symmray fermionic arrays | |
| `08-determinants_from_an_mps.py` | read the state back out as determinants; what a cutoff costs | |
| `09-orbital_order.py` | a reordered run read back out in the original orbital order | yes |

Start with `02` if you only read one: the distinction it draws is the one that decides what every
other example can and cannot do with each.

The engine is GPU-only. `05` and `06` print `SKIP` and exit 0 without a CUDA device rather than
running on the CPU stubs, whose energies differ (issue #19). `07` needs `quimb` and `symmray`,
which nothing else here does: `pip install quimb symmray`.

Reference documentation: [`docs/python/README.md`](../../../docs/python/README.md) for the format and the
API, [`docs/content/docs/examples/mps.mdx`](../../../docs/content/docs/examples/mps.mdx) for the same walkthrough as prose.
Gates: `just test tests/test_mps_io.py tests/test_mps_state.py tests/test_mps_quimb.py tests/test_mps_engine_state.py tests/test_ci_to_mps.py`.
