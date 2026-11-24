# Multi-node gates

Every multi-rank gate in `cpp/tests/CMakeLists.txt` runs on **one node**, because `mpirun -n 2`
cannot do otherwise. These gates add the cross-node layout. [#25](https://github.com/Algorithmiq/exa-dmrg/issues/25)
was first seen here, a deadlock in the default P/Q mode and a wrong energy that passed every
cross-rank consistency check, but it follows the rank count rather than the layout:
`compop_sweep_gpu_np6` and `parentless_grow_2rank` reproduce both on one card.

## The constraint that shapes all of this

The process layout is created from **outside** the container:

```
srun --mpi=pmix_v3 -N 2 --ntasks-per-node 4   singularity exec --nv image.sif   python driver.py
└──────────── makes the layout ────────────┘  └────────── runs in it ─────────┘
```

never the other way round — a container image ships no batch-system client (`exa_dmrg.sif` has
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
| hostfile | a file naming at least the requested hosts, from `EXA_DMRG_TEST_HOSTFILE`, `PBS_NODEFILE` or `LSB_DJOB_HOSTFILE` | `mpirun --hostfile ... --map-by ppr:T:node` |

`EXA_DMRG_TEST_MULTINODE=srun|hostfile` forces one. The ctest gates probe each candidate spelling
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
point `--hostfile` at the node list the batch system gives you. `EXA_DMRG_TEST_SRUN_MPI` overrides the
PMI flavour (default `pmix_v3`), for `run.sh` and the ctest gates alike. Where srun has no `pmix_v3`
(JUPITER, for one), the gates skip with "Invalid MPI type": pick a value from `srun --mpi=list`, or
set it empty for srun's default (`EXA_DMRG_TEST_SRUN_MPI= ctest ...`).

## The rungs

| rung | cell | expected |
|---|---|---|
| `mpi2` | CAS(10,10) M=1024 at np=8 | **PASS** |
| `distrib` | CAS(10,10) M=400 | **PASS** |
| `pq_25` | CAS(8,8) M=256, default P/Q | **PASS** (deadlocked before #25's fix) |

`run.sh` exits 0 only when every rung passes or skips.

## The cell

Each gate names its own cell in `EXA_DMRG_TEST_CELL="ncas,nelecas,M"`, so what is tested does not
depend on how it is run. The driver skips above `ncas` ranks, where small cells stop being
reliable.

CAS(4,4) is that case at np=8: correct to 7 ranks, and 5.7e-4 Ha below the exact CASCI
(-108.889674445633) at 8 ([#42](https://github.com/Algorithmiq/exa-dmrg/issues/42)). It is not a
claim about the work split, which is over spin-orbital pairs and leaves no rank empty. The gate
stays registered, so the run reports the limit rather than hiding it.

CAS(10,10) rather than CAS(8,8): before #25's fix, ncas 4, 8 and 12 deadlocked at np=8 in the
default mode while 6, 10 and 14 did not. `M=512` reproduces the PySCF CASCI
oracle to 3e-09 and is the cheapest point that does.
