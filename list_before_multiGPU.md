# Before moving to multi-GPU

Readiness checklist for running the PySCF interface (`python/gpu_dmrg_scf.py`) across multiple
ranks / GPUs. Written 2026-08-06 against commit `538a008`, on the branch `feat/pyscf_interface`.

Everything below was checked against the source rather than inferred. **What was verified in
this pass:**

| checked | result |
|---|---|
| `mpi4py` availability | 4.1.2, installed in `.venv` |
| measurement results across ranks | `MeasureSweep::finish()` **Allreduces** ([measure.cpp:186-190](src/qops/measure.cpp#L186-L190)) — RDMs and ⟨S²⟩ land on every rank |
| Ψ / energy across ranks | rank 0's are broadcast after each bond solve |
| engine configuration across ranks | rank 0 is authoritative, broadcast as plain bytes ([dmrg_qops.cpp:760-782](src/qops/dmrg_qops.cpp#L760-L782)) |
| OOC scratch on a shared filesystem | namespaced `host_pid_random` ([block_pager.cpp:41](src/qops/block_pager.cpp#L41)) — safe by construction |
| **the Hamiltonian across ranks** | **not broadcast, and not checked** |

Because everything downstream of the Hamiltonian is already rank-consistent, the list collapses
onto a single real blocker.

---

## The blocker

### 1. The integrals are not broadcast — each rank solves its own Hamiltonian

`fd_from_arrays` ([bindings_qops.cpp:53](src/qops/bindings_qops.cpp#L53)) builds the FCIDUMP from
whatever array *that rank* passed. Only `QopsOptions` is made rank-0-authoritative, and there is
no cross-rank consistency check on the Hamiltonian — `qops_all_agree_u64` is used only for
block-set structure agreement ([mpi_ops.cpp:156](src/qops/mpi_ops.cpp#L156)).

Under the documented launch — `srun --mpi=pmix -n <ranks> singularity exec --nv <img> python -u
driver.py` — every rank is an independent Python process running the whole PySCF script, so every
rank calls `mc.get_h1eff()` for itself. Issue #6 established that call is **not** byte-reproducible
under threaded BLAS: 19/20 repeat calls differ at `OMP_NUM_THREADS=4`, 0/20 at 1.

**Consequence.** Ranks build µ-terms from slightly different integrals, the Allreduced σ sums
contributions computed against different Hamiltonians, and rank 0's Ψ/energy broadcast papers over
the discrepancy. The result is a plausible wrong number rather than a crash. It also silently
breaks bit-determinism, which is a *guaranteed* property of this repo, and near-degenerate basins
it can flip which state is found — the #5/#6 interaction that is already documented.

**Fix.** Broadcast `h1e` / `eri` / `ecore` from rank 0 inside `_solve` when the communicator size
is > 1: mpi4py `Bcast` on contiguous float64 arrays, ~20 lines, Python-only (no C++ change), plus
the UHF tuple case. Note that `OMP_NUM_THREADS=1` is *not* an adequate substitute — it makes the
transformation deterministic within a process, but ranks may still differ across nodes with
different BLAS kernel selection.

**Effort: ~2 h including the gate.**

---

## Verify, don't assume

Cheap, and nothing in the suite today would catch a failure in any of them.

### 2. A 2-rank Python gate

`comm` is gated only at size 1 (bit-identical to serial) in `tests/python/test_engine_gates.py`.
Multi-rank is C++-only (`*_mpi2`). The gate needs: energy bit-identical to serial, RDMs identical
on every rank, and a CASSCF run completing without deadlock. This is what *proves* items 1 and 3-4
rather than arguing about them. Mirror the C++ `*_mpi2` pattern — an `mpirun`-driven pytest or a
driver script plus a CTest entry.

**Effort: ~3 h.**

### 3. One GPU per rank under the real launcher

`local_rank()` ([gpu_dmrg_scf.py:119-131](python/gpu_dmrg_scf.py#L119-L131)) reads
`OMPI_COMM_WORLD_LOCAL_RANK`, `SLURM_LOCALID`, `MV2_COMM_WORLD_LOCAL_RANK`, `MPI_LOCALRANKID`.
`SLURM_LOCALID` covers `srun --mpi=pmix`, but it has never been exercised. A silent fallthrough to
`-1` puts **every rank on device 0**, which looks like a working run at 1/N the speed.

**Effort: ~1 h, folded into item 2.**

### 4. `ooc` + `scratch_dir` at 2 ranks

Safe by construction (see the table above), but unverified from Python at more than one rank.

**Effort: ~30 min, folded into item 2.**

---

## Before the science is trustworthy at scale

### 5. A convergence protocol for issue #5

**The item that actually matters, and a scientific blocker rather than an engineering one.**

The entire point of multi-GPU is active spaces beyond exact CI — which means *always* truncating,
which is exactly the regime where the sweep can settle on a non-global fixed point with `dw == 0`
and nothing in the output flags it. At that size there is no CASCI to check against, so the
failure is undetectable by any means currently available to a user.

Today nothing in the suite sweeps bond dimension, and every example sits at or near
`4**(ncas//2)`. What is needed is a documented protocol — bond-dimension ladder, dw extrapolation,
and the energy-reconstruction invariant — plus a gate that enforces it, otherwise multi-GPU
produces numbers that cannot be validated.

**Effort: ~1 day for the gate plus the worked example.**

### 6. Expose `project()`

`DMRGCI` has no passthrough; the extrapolation ladder is C++-only. It is the natural way to run
large cases and to obtain an M→∞ estimate, and it is the mechanism item 5's protocol would lean
on. It ramps straight through the affected band by construction, so it needs item 5 first.

**Effort: ~3 h.**

---

## Ergonomics

Do them, but they do not block.

### 7. Rank-0-only logging

Every rank prints its own `[qops]` lines and its own PySCF log. At 8 ranks the output is
unreadable. **~1 h.**

### 8. An MPI example

The launch recipe lives in `CLAUDE.md` and the `.def` container files; `examples/python/` has
nothing. The only grep hit is a docstring mention of `settings.MPIPREFIX` in `dmrgscf_h8.py`,
which is about *upstream* dmrgscf's subprocess backend and does not apply here. **~2 h.**

### 9. `comm` is undocumented in the API section

It appears once in `python/README.md`, inside the engine-gates paragraph, and is absent from the
constructor documentation. **~15 min.**

---

## Recommended order

| stage | items | effort | what it buys |
|---|---|---|---|
| **minimum to flip multi-GPU on** | 1 + 2 (with 3, 4 folded in) | ~half a day | a multi-rank answer that is trustworthy at all |
| **before trusting the physics** | 5, then 6 | ~1.5 days | a way to tell a converged large run from a trapped one |
| **before anyone else uses it** | 7, 8, 9 | ~half a day | readable output, a runnable launch, documented API |

Items 1-4 are engineering and can be finished and gated. Item 5 is the one that determines whether
multi-GPU results mean anything, and it is worth doing *before* the first large production run
rather than after a result has to be retracted.
