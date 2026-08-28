# Multi-node gates

Every multi-rank gate in `tests/CMakeLists.txt` used to run on **one node**, because
`mpirun -n 2` cannot do otherwise. That gap is not academic: both faces of
[#25](https://github.com/Algorithmiq/gpu-dmrg/issues/25) live strictly beyond the node boundary.
The default P/Q mode *deadlocks* on cells that are fine on a single node, and the mode that does
complete there once returned a wrong energy while passing **every** cross-rank consistency
assertion the suite has — identical energy on all ranks, identical RDMs, identical orbitals.
Nothing in CI could see either one.

## The constraint that shapes all of this

On a Slurm site the process layout is created from **outside** the container:

```
srun --mpi=pmix_v3 -N 2 --ntasks-per-node 4   singularity exec --nv image.sif   python driver.py
└──────────── makes the layout ────────────┘  └────────── runs in it ─────────┘
```

never the other way round — a container image ships no Slurm client (`dmrg_qops.sif` has `mpirun`
and `mpiexec`, and no `srun`, `sbatch` or `scontrol`). So a ctest gate running *inside* the image
cannot create a cross-node layout at all.

Hence two halves, which are the same drivers either way:

| | where | what it does off a multi-node box |
|---|---|---|
| `pyscf_dmrgci_multinode`, `twogpu_multinode` | ctest | **skips**, naming the reason — no `srun`, not in an allocation, or too few nodes |
| `run.sh` | here | skips the same way, and is what actually runs them where the suite is containerized |

A skip is the honest outcome. What must never happen again is the coverage quietly *not existing*.

## Running it

```sh
tests/multinode/run.sh --nodes 2 --tasks-per-node 4
tests/multinode/run.sh --nodes 2 --tasks-per-node 4 --exec 'singularity exec --nv image.sif'
```

From a batch script, **not** under `srun` — `run.sh` opens its own steps and nesting one inside
another deadlocks on the allocation. `leonardo.sbatch` next to this file is a worked example.
`DMRG_TEST_SRUN_MPI` overrides the PMI flavour (default `pmix_v3`).

## The rungs

| rung | cell | expected |
|---|---|---|
| `mpi2` | CAS(10,10) M=1024 at np=8 | **PASS** |
| `distrib` | CAS(10,10) M=400 | **PASS** |
| `deadlock_25` | CAS(8,8) M=256, default P/Q | **HUNG** — this is #25 |
| `deadlock_25_modeA` | the same cell, `pq_stored=1` | **PASS** |

`run.sh` exits 0 when only `deadlock_25` fails, because that is the documented state of #25 rather
than a result of the run. Delete both deadlock rungs when the issue closes.

The last two are a **pair**, and the pairing is what gives the first one meaning: the same cell
that does not finish inside a 420 s cap in the default mode completes in seconds with
`pq_stored=1`, which is what makes it a deadlock rather than a slow cell.

## Why the cell changes with the rank count

`mpi2_driver.cell_for()` picks CAS(4,4) at np ≤ 4 and CAS(10,10) above it. Four orbitals is three
bonds — at np=8 there are more ranks than bonds, no rank owns anything (`working_ranks = 0/8`,
~0.1 MiB each), and the answer measurably *is* wrong there for that reason alone. np-generic
checks are worth nothing on an active space too small to spread over the ranks running them.

CAS(10,10) rather than the obvious CAS(8,8): `M = 4**5 = 1024` is the exact bond dimension, so the
PySCF CASCI oracle stays a hard equality, and it passes at np=8 in *both* P/Q modes. CAS(8,8) is
one of the cells that deadlocks (#25 — ncas 4, 8 and 12 hang at np=8; 6, 10 and 14 do not), so it
belongs in the reproducer, not in a gate that is meant to be green.

`DMRG_TEST_CELL="ncas,nelecas,M"` overrides the choice; the ctest gates never set it.
