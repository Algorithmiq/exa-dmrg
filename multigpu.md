# Multi-GPU — phase start

**This document marks the boundary.** Everything before it is the single-rank PySCF `fcisolver`
interface (`python/gpu_dmrg_scf.py`), which is finished and gated. Everything after it is multi-rank
/ multi-GPU work. Nothing in `src/` or `python/` implements what is described below — like
[plan.md](plan.md) and [orbital-optimization.md](orbital-optimization.md), this is a design
document for unimplemented work, and its present tense is aspirational.

Opened 2026-08-07 at `b968cfa`, on the branch `feat/pyscf_interface`. Tagged `pre-multigpu`.

## Where the code stands at this commit

| | |
|---|---|
| interface | `DMRGCI` / `UDMRGCI` + `DMRGSCF` / `DMRGCASCI` shortcuts, in-process via nanobind |
| suite | 201 passed, 1 xfailed, ~157 s (`tests/python/`) |
| GPU | proven taken, not silently demoted — 3.8× on N2/cc-pVDZ CAS(10,10) M=200, device memory allocated only on the GPU arm, gated by `TheGpuPathIsActuallyTaken` |
| truncated regime | covered — bond-dimension ladder, dw extrapolation, trap detection |
| MPI from Python | `comm` is plumbed and gated **at size 1 only** |

The GPU-only policy is structural, not a default: `self.gpu = True` is hardcoded, `gpu` is not a
constructor keyword, and there is no `gpu` key in the `tuning` table. Reaching the CPU executor
takes a deliberate attribute assignment.

## Closed since the readiness checklist was written (`538a008`)

- **A convergence protocol for issue #5** — was the scientific blocker, and the reason it mattered
  most here: multi-GPU exists to run active spaces beyond exact CI, i.e. *always* truncating, which
  is exactly the regime where a sweep can settle on a non-global fixed point with `dw == 0` and no
  CASCI to check against. Now covered by [tests/python/test_truncated_convergence.py](tests/python/test_truncated_convergence.py)
  (20 tests + 1 xfail) and the re-runnable [examples/qops/convergence_ladder.py](examples/qops/convergence_ladder.py),
  whose `extrapolate()` refuses to fit outside the asymptotic regime rather than printing confident
  nonsense. Findings: the warm-up seed *moves* the trap by up to 79 mHa but **no seed rule is
  safe** (clean sets for different systems are disjoint); the RDM energy-reconstruction invariant
  does **not** detect trapping, because a trapped state is self-consistent; ⟨S²⟩ is the best
  oracle-free detector but misses the OH trap. Posted to issue #5.
- **`project()` from Python** — deliberately **not** exposed. `DMRGCI.project()` was written, found
  to silently desync the driver (`mc.e_tot` stale while the RDMs follow the projection, 35.5 mHa
  apart), and reverted in `d857dd9`. The raw `_dmrg_qops.Dmrg.project` is gated instead
  ([tests/python/test_project_ladder.py](tests/python/test_project_ladder.py)). Anything at scale
  that wants the extrapolation ladder drives the engine object directly.
- **Scratch root** — the engine default ended at the *current working directory*. Now
  `lib.param.TMPDIR/dmrg` (`ba2b3b2`), so a shared filesystem gets a predictable, reapable root
  instead of pages under whatever directory the job was launched from.
- **OOC under real pressure** — [tests/python/test_ooc_at_scale.py](tests/python/test_ooc_at_scale.py)
  gates bit-identity *and* that paging actually happened, at CAS(10,10)/M=256. Single rank.

## The blocker

### 1. The integrals are not broadcast — each rank solves its own Hamiltonian

`fd_from_arrays` ([bindings_qops.cpp:53](src/qops/bindings_qops.cpp#L53)) builds the FCIDUMP from
whatever arrays *that rank* passed. Only `QopsOptions` is made rank-0-authoritative
([dmrg_qops.cpp:760-782](src/qops/dmrg_qops.cpp#L760-L782)); there is no cross-rank consistency
check on the Hamiltonian (`qops_all_agree_u64` covers block-set structure only,
[mpi_ops.cpp:156](src/qops/mpi_ops.cpp#L156)).

Under the documented launch — `srun --mpi=pmix -n <ranks> singularity exec --nv <img> python -u
driver.py` — every rank is an independent Python process running the whole PySCF script, so every
rank calls `mc.get_h1eff()` for itself. Issue #6 established that call is **not** byte-reproducible
under threaded BLAS: 19/20 repeat calls differ at `OMP_NUM_THREADS=4`, 0/20 at 1.

**Consequence.** Ranks build µ-terms from slightly different integrals, the Allreduced σ sums
contributions computed against different Hamiltonians, and rank 0's Ψ/energy broadcast papers over
the discrepancy. A plausible wrong number, not a crash. It also breaks bit-determinism, which is a
*guaranteed* property of this repo, and near a degenerate basin it can flip which state is found —
the #5/#6 interaction.

**Fix.** Broadcast `h1e` / `eri` / `ecore` from rank 0 inside `_solve` when the communicator size
is > 1: mpi4py `Bcast` on contiguous float64 arrays, ~20 lines, Python-only, plus the UHF tuple
case. `OMP_NUM_THREADS=1` is *not* an adequate substitute — it makes the transformation
deterministic within a process, but ranks on different nodes may still select different BLAS
kernels.

**Effort: ~2 h including the gate.**

## Verify, don't assume

Cheap, and nothing in the suite today would catch a failure in any of them.

### 2. A 2-rank Python gate

Multi-rank is C++-only today (`*_mpi2`). The gate needs: energy bit-identical to serial, RDMs
identical on every rank, and a CASSCF run completing without deadlock. This is what *proves* items
1 and 3-4 rather than arguing about them. Mirror the C++ `*_mpi2` pattern — an `mpirun`-driven
pytest or a driver script plus a CTest entry. **~3 h.**

### 3. One GPU per rank under the real launcher

`local_rank()` ([gpu_dmrg_scf.py:147](python/gpu_dmrg_scf.py#L147)) reads
`OMPI_COMM_WORLD_LOCAL_RANK`, `SLURM_LOCALID`, `MV2_COMM_WORLD_LOCAL_RANK`, `MPI_LOCALRANKID`.
`SLURM_LOCALID` covers `srun --mpi=pmix` but has never been exercised. A silent fallthrough to `-1`
puts **every rank on device 0** — a working-looking run at 1/N the speed.

Sharper than it was at single rank, because the device decision is collective:
`use_gpu = opts.gpu && cuda_available()` then `qops_allreduce_min`
([dmrg_qops.cpp:827-834](src/qops/dmrg_qops.cpp#L827-L834)). **One rank without a visible device
demotes every rank to the CPU executor**, silently and with correct energies. **~1 h, folded into
item 2.**

### 4. `ooc` + `scratch_dir` at 2 ranks

Safe by construction — the pager namespaces its tree `host_pid_random`
([block_pager.cpp:41](src/qops/block_pager.cpp#L41)) — but unverified from Python above one rank,
and now with a shared default root under `TMPDIR/dmrg` rather than per-job cwds.
**~30 min, folded into item 2.**

## Observability

Both are C++ (small binding additions), both matter more at scale than they did at one rank.

### 5. `cuda_available()` is not exposed to Python

There is no way for a driver script to assert up front that it is about to use the GPU. The
existing gate infers it from `gpu_vram_peak_mib()`, a process-wide high-water mark, which works but
is indirect and needs a subprocess per arm. With item 3's collective demotion, a one-line binding
is the difference between a rank reporting "no device" and an 8-rank job quietly running on CPUs.

### 6. The per-bond Davidson fallback is invisible

`davidson_bs_gpu` returns NaN when the device path is unavailable and the host loop takes that bond
([dmrg_qops.cpp:713-727](src/qops/dmrg_qops.cpp#L713-L727)). This is *correct* and collective by
construction — `GpuDavidsonFallback` is thrown only where all ranks throw together
([cuda_comp.hpp:172-178](include/qops/cuda_comp.hpp#L172-L178)) — so it is an observability gap,
not a correctness one. But there is no counter and no log outside `debug`, so on a large run the
most likely way performance quietly collapses leaves no trace. A counter on the session, surfaced
next to `sweeps_done()`, is enough.

## Ergonomics

Do them, but they do not block.

7. **Rank-0-only logging.** Every rank prints its own `[qops]` lines and its own PySCF log. At 8
   ranks the output is unreadable. **~1 h.**
8. **An MPI example.** The launch recipe lives in `CLAUDE.md` and the `.def` files; `examples/python/`
   has nothing. **~2 h.**
9. **`comm` is undocumented in the API section** — it appears once in `python/README.md` inside the
   engine-gates paragraph, and is absent from the constructor documentation. **~15 min.**

## Deferred from the single-rank phase

Not multi-GPU work, but open, and listed here so the boundary is honest about what it is stepping
over: `examples/python/orbital_analysis.py` (written, untracked, never run), a DMRG-scale example
(every example today sits at ≤10 orbitals near the exact ceiling), `docs/pyscf.qmd` (the interface
is documented only in `python/README.md`, which Quarto never renders), and the `/tmp/dmrgscf-*`
chkfile leak.

One structural gap vs `pyscf/dmrgscf` also stays open: it has a staged sweep schedule
(`scheduleSweeps` / `scheduleMaxMs` / `scheduleTols` / `scheduleNoises`, `generate_schedule()`);
ours is a parked design comment (`default_schedule`) in `gpu_dmrg_scf.py`. It is worth more now
than it was — a staged re-optimizing schedule is one of the two candidate remedies for issue #5,
and the evidence says no single `warmup_bond` fixes it.

## Recommended order

| stage | items | effort | what it buys |
|---|---|---|---|
| **minimum to flip multi-GPU on** | 1 + 2 (3, 4 folded in) | ~half a day | a multi-rank answer that is trustworthy at all |
| **before a long run** | 5, 6 | ~2 h | knowing which hardware actually ran it |
| **before anyone else uses it** | 7, 8, 9 | ~half a day | readable output, a runnable launch, documented API |

Items 1-4 are the ones that decide whether a multi-rank number means anything. Do them, and gate
them, before the first large production run rather than after a result has to be retracted.
