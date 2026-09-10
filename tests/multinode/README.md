# Multi-node gates

Every multi-rank gate in `tests/CMakeLists.txt` used to run on **one node**, because `mpirun -n 2`
cannot do otherwise, and both faces of
[#25](https://github.com/Algorithmiq/gpu-dmrg/issues/25) live strictly beyond the node boundary:
the default P/Q mode *deadlocks* on cells that are fine on a single node, and the mode that does
complete there once returned a wrong energy while passing every cross-rank consistency assertion
the suite has — identical energy, RDMs and orbitals on all ranks. Nothing in CI could see either.

## The constraint that shapes all of this

The process layout is created from **outside** the container:

```
srun --mpi=pmix_v3 -N 2 --ntasks-per-node 4   singularity exec --nv image.sif   python driver.py
└──────────── makes the layout ────────────┘  └────────── runs in it ─────────┘
```

never the other way round — a container image ships no batch-system client (`dmrg_qops.sif` has
`mpirun` and `mpiexec`, and no `srun`, `sbatch` or `scontrol`). So a ctest gate running *inside*
the image cannot create a cross-node layout at all.

Hence two halves, the same drivers either way:

| | where | what it does off a multi-node box |
|---|---|---|
| `pyscf_dmrgci_multinode`, `twogpu_multinode` | ctest | **skips**, naming the reason — no launcher that can place ranks on a second node, or too few nodes in the job |
| `run.sh` | here | skips the same way, and is what runs them where the suite is containerized |

## Which launcher

Neither half is tied to one batch system. Two mechanisms cover the field, tried in this order:

| mechanism | when it applies | what it runs |
|---|---|---|
| resource-manager launcher | `srun` on `PATH` and a Slurm allocation of at least the requested nodes | `srun --nodes N --ntasks-per-node T` |
| hostfile | a file naming at least the requested hosts, from `DMRG_TEST_HOSTFILE`, `PBS_NODEFILE` or `LSB_DJOB_HOSTFILE` | `mpirun --hostfile ... --map-by ppr:T:node` |

`DMRG_TEST_MULTINODE=srun|hostfile` forces one. The ctest gates probe each candidate spelling
with `true` before using it, so a launcher that rejects the OpenMPI flags falls through to the
MPICH ones rather than failing the gate.

## Running it

```sh
tests/multinode/run.sh --nodes 2 --tasks-per-node 4
tests/multinode/run.sh --nodes 2 --tasks-per-node 4 --exec 'singularity exec --nv image.sif'
tests/multinode/run.sh --nodes 2 --tasks-per-node 4 --hostfile ~/hosts.txt
```

From a batch script, **not** under `srun`: `run.sh` opens its own steps and nesting deadlocks on
the allocation. `slurm.sbatch` next to this file is a worked example for a Slurm site; elsewhere
point `--hostfile` at the node list the batch system gives you. `DMRG_TEST_SRUN_MPI` overrides the
PMI flavour (default `pmix_v3`).

## The rungs

| rung | cell | expected |
|---|---|---|
| `mpi2` | CAS(10,10) M=1024 at np=8 | **PASS** |
| `distrib` | CAS(10,10) M=400 | **PASS** |
| `deadlock_25` | CAS(8,8) M=256, default P/Q | **HUNG** — this is #25 |
| `deadlock_25_modeA` | the same cell, `pq_stored=1` | **PASS** |

`run.sh` exits 0 when only `deadlock_25` fails, because that is the documented state of #25 rather
than a result of the run. Delete both deadlock rungs when the issue closes.

The last two are a pair, and the pairing is what gives the first one meaning: the same cell that
does not finish inside a 420 s cap in the default mode completes in seconds with `pq_stored=1`.

## The cell

Each gate names its own cell in `DMRG_TEST_CELL="ncas,nelecas,M"`, so what is tested does not
depend on how it is run. The driver skips above `ncas` ranks, where small cells stop being
reliable.

CAS(4,4) is that case at np=8. Measured on 2 nodes, one rank per card, against an exact CASCI of
-108.889674445633:

| np | default P/Q | `PQ_STORED=1` |
|---|---|---|
| 2, 3, 4, 5 | correct | correct |
| 6, 7 | **hung** at a 120 s cap | correct |
| 8 | **hung** | completes, wrong by 2.5 mHa |

That is [#25](https://github.com/Algorithmiq/gpu-dmrg/issues/25) on a second cell, not something
this gate owns. The `ncas` guard is one rank tighter than the onset, and no gate runs at 5, 6 or
7. It is not a claim about the work split, which is over spin-orbital pairs and leaves no rank
empty ([#42](https://github.com/Algorithmiq/gpu-dmrg/issues/42)). The gate stays registered, so
the run reports the limit rather than hiding it.

CAS(10,10) rather than the obvious CAS(8,8): it passes at np=8 in *both* P/Q modes, while
CAS(8,8) deadlocks (#25 — ncas 4, 8 and 12 hang at np=8; 6, 10 and 14 do not), so CAS(8,8)
belongs in the reproducer, not in a gate meant to be green. `M=512` reproduces the PySCF CASCI
oracle to 3e-09 and is the cheapest point that does.
