# MPS storage examples

Short, one idea each, on H2O/STO-3G with every orbital active (`09` uses LiH/STO-3G), so pyscf's
own CISD and FCI are available as independent references.

They import `exa_dmrg.state` directly, so they run in the project environment (`just build`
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
| `10-from_a_pyscf_run.py` | a PySCF CASCI's state, `mc.export_state()`, saved, loaded and read out as determinants | yes |

Start with `02` if you only read one: the distinction it draws is the one that decides what every
other example can and cannot do with each.

The engine is GPU-only. `05`, `06`, `09` and `10` need a CUDA device; `05`, `06` and `10` print
`SKIP` and exit 0 without one rather than running on the CPU stubs, whose energies differ
(issue #19). `07` needs `quimb` and `symmray`,
which nothing else here does: `pip install quimb symmray`.

Reference documentation: [`docs/content/docs/api.mdx`](../../../docs/content/docs/api.mdx) for the
`Mps` API, [`docs/python/README.md`](../../../docs/python/README.md) for the `state.ci` and `state.io`
functions, [`docs/content/docs/examples/mps.mdx`](../../../docs/content/docs/examples/mps.mdx) for the
same walkthrough as prose.
Gates: `just test tests/test_mps_io.py tests/test_mps_state.py tests/test_mps_dets.py tests/test_mps_quimb.py tests/test_mps_overlap.py tests/test_mps_engine_state.py tests/test_ci_to_mps.py`.
