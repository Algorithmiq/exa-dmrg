# Multi-GPU — phase start

**This document marks the boundary.** Everything before it is the single-rank PySCF `fcisolver`
interface (`python/gpu_dmrg_scf.py`), which is finished and gated. Everything after it is multi-rank
/ multi-GPU work. Most of what is described below is still unimplemented — like
[plan.md](plan.md) and [orbital-optimization.md](orbital-optimization.md), this is largely a design
document, and unless a section says **DONE** its present tense is aspirational. Items 1-4 are the
exception: they are implemented and gated as of 2026-08-07.

Opened 2026-08-07 at `b968cfa`, on the branch `feat/pyscf_interface`. Tagged `pre-multigpu`.

**Two scopes, and they are not the same job.** Items 1-9 below make a multi-rank number *trustworthy*
— without them a run can be wrong, or right by luck, or right at 1/N the speed. "Part II" is what
makes it *fast*, and almost none of it was written down before. Do not read the first list as a
definition of done for multi-GPU; read it as the entry fee.

`origin/fixes` was merged in after this document was opened, and it moved the forming and profiling
ground under it: the source-exchange ring path is **removed** (`c09bd6b`) and P/Q forming is back to
output-side communication (`6adb288`), a collective-throughput probe exists
(`DMRG_QOPS_NET_PROBE`, `4415198`), region-broadcast volume is counted, and the executor's
reduction kernels have their own breakdown. Claims below are stated against the post-merge tree.

## Where the code stands at this commit

| | |
|---|---|
| interface | `DMRGCI` / `UDMRGCI` + `DMRGSCF` / `DMRGCASCI` shortcuts, in-process via nanobind |
| suite | 207 passed, 1 xfailed, ~163 s (`tests/python/`) |
| GPU | proven taken, not silently demoted — 3.8× on N2/cc-pVDZ CAS(10,10) M=200, device memory allocated only on the GPU arm, gated by `TheGpuPathIsActuallyTaken` |
| truncated regime | covered — bond-dimension ladder, dw extrapolation, trap detection |
| MPI from Python | ~~`comm` is plumbed and gated **at size 1 only**~~ → gated at 2 ranks on real GPUs by `pyscf_dmrgci_mpi2` (items 1-4) |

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
*guaranteed* property of this repo.

**Measured 2026-08-07, and it is far worse than "slightly different".** Two ranks running the same
script on the same box, N2/cc-pVDZ CAS(4,4):

| quantity | max cross-rank difference |
|---|---|
| RHF total energy | 1.4e-14 |
| MO energies | 4.2e-14 |
| **MO coefficients** | **1.25** |
| CAS `h1eff` | 4.9e-14 |
| **CAS `eri`** | **1.15e-02** |
| **DMRG energy, np=2, no broadcast** | **4.8e-03 Ha vs pyscf CASCI** |

The mechanism is **degeneracy, not rounding**. That active space is exactly degenerate — the
π/π\* pairs, active MO energies `[-0.50714749, -0.50714749, 0.04511895, 0.04511895]`, gaps of
7e-15. Eigenvectors *within* a degenerate subspace are not determined by the eigenproblem, so
LAPACK's choice is decided by rounding, and issue #6's 1e-13 drift is amplified into an
**order-unity basis rotation**. The SCF agrees to 1e-14 on every physical quantity and the ranks
still end up in different orbital bases.

So the error is not the 1e-13 the #6 framing suggests: it is milli-Hartree, on a lossless-M
CAS(4,4) that should be exact FCI, on a molecule anyone would pick as a first test. And it gets
*more* likely with active-space size, since near-degeneracy is the reason to run DMRG at all.
`OMP_NUM_THREADS=1` is not a mitigation of any kind here — it removes the seed of the divergence
on one node, not the amplification, and ranks on different nodes may still select different
BLAS kernels.

**Fix — DONE, in two layers.** Synchronize the *cause* where it can be reached, and keep a
backstop where it cannot. All in [gpu_dmrg_scf.py](python/gpu_dmrg_scf.py), Python only.

**Layer 1 — `sync_orbitals` (the cause).** Broadcast rank 0's `mo_coeff` / `mo_energy` / `mo_occ`,
in place, unrestricted tuples included. Called from `_install`, so both shortcut constructors get
it, and exported for drivers that build their own objects. For CASSCF a single sync is *not*
enough: every macroiteration recomputes the orbitals per rank under threaded BLAS, so the
divergence is re-seeded each time and a near-degenerate active space re-amplifies it. `_sync_macro_`
installs a `mc.callback` — PySCF's own per-macroiteration hook, used by both `mc1step` and
`mc2step` — that re-broadcasts `locals()['mo']` in place (rebinding would not propagate, since
`locals()` is a snapshot). It **chains onto any existing callback** rather than replacing it;
`mc.callback` is user-facing.

The callback alone was measured to be **insufficient**, and the reason is worth recording because
it would not have been found by reasoning: both `CASCI` and `CASSCF` finish by diagonalizing the
generalized Fock matrix to produce *canonical* orbitals — the `mo_coeff` the caller gets back. That
is another per-rank degenerate eigenproblem, and it fires **after** the last callback, so a CASSCF
whose entire trajectory was synchronized still ended with the ranks holding different orbitals. So
the exits are wrapped too, syncing on return. `kernel` and `casci` are *distinct methods* on
`CASCI`, not aliases, and both need it; `mc1step`/`mc2step` delegate to `kernel` and do not.

**Layer 2 — `_sync_integrals` / `_bcast_integrals` (the backstop).** An mpi4py `Bcast` of rank 0's
`h1e`/`eri`/`ecore` in `_solve`, covering the UHF 5-array shape through the same code. Two reasons
it stays even with layer 1 in place: synchronized orbitals still leave each rank running its own
threaded `ao2mo`, so the integrals agree to ~1e-13 rather than bit-exactly, and **bit-determinism
is a guaranteed property of this repo**; and the dmrgscf-native usage pattern
(`mc = mcscf.CASCI(...); mc.fcisolver = DMRGCI(mol)`) never passes through `_install`, so this
module cannot reach its orbitals at all. There, layer 2 is the only thing carrying correctness.

Shapes are `bcast` and compared before the payload in both layers — a shape disagreement means the
ranks disagree about the active space itself, which no broadcast can repair, and it is the only
cross-rank consistency check on the Hamiltonian that exists. Non-root ranks receive integrals into
*copies*: `_c` returns its argument unchanged when it is already contiguous fp64, so receiving in
place would overwrite PySCF's own `get_h1eff()` result mid-CASSCF. Serial cost is one `os.environ`
lookup — `launcher_size()` decides from the launcher's variables, so a one-rank run never even
imports mpi4py.

**On the volume, because moving integrals every solver call is not free.** The broadcast happens
on the integrals *as PySCF hands them over*, before `_normalize_integrals`. That matters: CASCI and
CASSCF pass a 4-fold-packed `(npair, npair)` ERI and it is normalization that expands it to a dense
`ncas⁴`, so broadcasting the packed form moves **~4× less** for an identical result — `restore(1)`
is a deterministic reshape every rank can do for itself. Scale of the two layers:

| | moved | how often |
|---|---|---|
| `mo_coeff` | O(nao·nmo) — ~80 kB at nao = nmo = 100 | once per macroiteration |
| packed ERI | O(ncas⁴/4) — ~13 MB at ncas = 50, ~204 MB at ncas = 100 | once per solver call |

So layer 1 is ~100× cheaper than layer 2 *and* is the one that fixes the orbital trajectory —
which is why it is the primary. Layer 2 remains O(ncas⁴) against a solve that is O(K³M²) per
sweep, i.e. asymptotically negligible except at small M, but it is the term to watch if the
active space grows faster than the bond dimension. `pyscf_dmrgci_mpi2` prints both sizes and their
measured `Bcast` rate every run, so the number is observed rather than assumed.

Gated by `pyscf_dmrgci_mpi2` ([tests/python/mpi2_driver.py](tests/python/mpi2_driver.py)). The
integral layer is tested **adversarially** — non-root ranks are handed integrals corrupted by
~1e-3 Ha and must still return rank 0's energy — and deliberately through the *native* pattern, so
it is exercised with no orbital sync underneath it. The orbital layer is checked separately, on
the shortcut pattern, both at construction and after a full CASSCF (the macro sync holding for the
whole trajectory, not just its start). Verified to have teeth: with the integral broadcast disabled
the adversarial check fails on 0/2 ranks, the *uncorrupted* CASCI fails by the 4.8 mHa above, and
CASSCF stops converging altogether.

## Verify, don't assume

Cheap, and nothing in the suite today would catch a failure in any of them.

### 2. A 2-rank Python gate — DONE

`pyscf_dmrgci_mpi2`: `mpirun -n 2` over
[tests/python/mpi2_driver.py](tests/python/mpi2_driver.py), wired in
[tests/CMakeLists.txt](tests/CMakeLists.txt) next to the C++ `*_mpi2` gates. Not pytest and not
named `test_*` — the `pyscf_dmrgci` gate globs that directory and must not collect a file that
needs a launcher.

Checks, all six: the adversarial integral broadcast (item 1); a distinct `gpu_device` per rank and
no fallthrough to −1 (item 3); the GPU executor taken on *every* rank, which is what catches the
collective demotion; DMRG-CASCI against pyscf's own CASCI, an oracle rather than a pinned number;
energy, both 1-RDMs, the 2-RDM and the discarded weight **bit-identical** across ranks; OOC +
`scratch_dir` at 2 ranks (item 4); and DMRGSCF reaching the published reference without deadlock.

One correction to what this section originally asked for: **"energy bit-identical to serial" is
not a property this code has, or should.** The µ-terms are rank-partitioned and σ is Allreduced,
so the summation order genuinely differs with rank count. Bit-identity is the right assertion
*across ranks* — rank 0's Ψ and energy are broadcast after each bond solve, so any drift there is
a real defect — and a tolerance against an oracle is the right assertion for the answer, exactly
as the C++ `*_mpi2` gates do it (`< 1e-9` against FCI).

Collective discipline is load-bearing in the driver and is documented at the top of the file: no
check may raise or return early on one rank, since that leaves the others blocked in a collective
and a hung gate is worse than a failing one. Failures are counted, the sequence of collectives is
identical on every rank, and the exit code is agreed by an allreduce. Self-skips (exit 0) unless
every rank sees its own CUDA device, so it stays green on 1-GPU and CPU-only machines.

### 3. One GPU per rank under the real launcher — PARTLY DONE (enforced; `SLURM_LOCALID` untested)

`local_rank()` ([gpu_dmrg_scf.py:147](python/gpu_dmrg_scf.py#L147)) reads
`OMPI_COMM_WORLD_LOCAL_RANK`, `SLURM_LOCALID`, `MV2_COMM_WORLD_LOCAL_RANK`, `MPI_LOCALRANKID`.
`SLURM_LOCALID` covers `srun --mpi=pmix` but has never been exercised. A silent fallthrough to `-1`
puts **every rank on device 0** — a working-looking run at 1/N the speed.

Sharper than it was at single rank, because the device decision is collective:
`use_gpu = opts.gpu && cuda_available()` then `qops_allreduce_min`
([dmrg_qops.cpp:827-834](src/qops/dmrg_qops.cpp#L827-L834)). **One rank without a visible device
demotes every rank to the CPU executor**, silently and with correct energies.

Now gated under **OpenMPI** by `pyscf_dmrgci_mpi2` — `local_rank()` resolves `[0, 1]` and both
ranks allocate device memory, so the demotion path is covered. `SLURM_LOCALID` under
`srun --mpi=pmix` remains **unexercised**; the gate cannot reach it without a Slurm machine, so
this is closed only for the launcher CI can run.

**One GPU per rank is the contract — decided 2026-08-10, and now enforced.** Not a preference and
not a default: sharing a card between ranks does not degrade gracefully, it *hangs*. Measured on
2 × RTX 3090 with `mpirun -n 4`:

- `local_rank()` hands back 0,1,2,3; devices 2 and 3 do not exist.
- `gpu_set_device` fails, and the engine warns to stderr and **falls back to the default device**
  ([dmrg_qops.cpp:802-804](src/qops/dmrg_qops.cpp#L802-L804)). Three ranks pile onto card 0 —
  observed as **813 MiB on GPU 0 against 270 MiB on GPU 1**.
- NCCL switches itself off, correctly, because the duplicate-device check now fires.
- The run **hangs**: two ranks spinning at 99% CPU in the MPI progress loop, two idle at 3%, **0%
  GPU utilisation on both cards**, for minutes — where the same job at 2 ranks finished in 10 s.

Every step is silent; the only signal is a `cudaSetDevice` warning lost in launcher noise. On a
cluster that is a wasted allocation with no diagnosis. `_check_one_gpu_per_rank`
([gpu_dmrg_scf.py](python/gpu_dmrg_scf.py)) now turns it into a startup error naming the rank, the
resolved device, the visible device count and the ranks-per-node. It is collective — the flag is
allreduced so every rank raises together, since raising on one rank alone reproduces the very hang
it replaces — and an explicit `gpu_device` bypasses it, that being a deliberate placement decision.

**The guard is Python-side only.** The C++ gates and any direct `run_dmrg_qops` driver still take
the old fallback path, so `mpirun -n 4` on a 2-GPU box will still hang there. Worth an equivalent
check in `dmrg_qops.cpp` next to the existing `gpu_set_device` warning, where it would cover both
engines and every entry point.

Gated at the useful size by `twogpu_2rank` ([tests/python/twogpu_2rank.py](tests/python/twogpu_2rank.py)):
CAS(10,10) at M=400, asserting distinct devices, real per-rank allocation, identical energies, the
same answer as one GPU, and — the property that adding a card is *for* — that the working set
distributes, ~600 MiB on one GPU becoming ~300 MiB on each of two. It asserts no timing, on purpose:
at that size np=2 is a shade slower than np=1 (10.3 s vs 9.6 s), because the per-Davidson-iteration
collectives dominate and fp64 on consumer Ampere runs at 1/64 rate. Gating a speedup there would
encode a hardware accident as a requirement.

**A trap worth recording, found while bringing NCCL up.** NCCL activates only when every rank owns
a distinct GPU, and `qops_nccl_bootstrap` decides that by allgathering `gpu_current_device()` and
looking for duplicates ([mpi.cpp:127-131](src/qops/mpi.cpp#L127-L131)) — it compares **logical
ordinals, not physical devices**. So the obvious per-rank `CUDA_VISIBLE_DEVICES` mask is the
*wrong* fix: every masked rank then reports ordinal 0, the duplicate check fires, and NCCL is
silently disabled even though the mapping is correct. Setting the ordinal per rank with both
devices visible is what works. Verify from the banner, never by assumption:
`[qops] MPI np=2 · GPU=on · device collectives: NCCL (NVLink/GPUDirect)`.

### 4. `ooc` + `scratch_dir` at 2 ranks — DONE

Safe by construction — the pager namespaces its tree `host_pid_random`
([block_pager.cpp:41](src/qops/block_pager.cpp#L41)) — and now verified from Python at 2 ranks by
`pyscf_dmrgci_mpi2`: the OOC energy reproduces the in-RAM one exactly (`dE = 0.000e+00`) and is
identical on both ranks, off the shared default root under `TMPDIR/dmrg`.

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

## Part II — what "optimal" additionally requires

Items 1-9 buy a trustworthy number. Nothing in them makes the code *good* at using many GPUs. This
part is the gap, and it is ordered by dependency: you cannot tune what you cannot see, so the
instrumentation comes before the optimization.

### The state of the evidence

There is **no scaling study in this repo.** No efficiency figure, no scaling plot, no rank-count
sweep — not in `docs/`, `examples/`, `tests/`, or the history.
[docs/performance/index.qmd](docs/performance/index.qmd) is seven lines and says *under
construction*.

Multi-rank runs have happened — the `mpi_ops`, `renorm_bs` and `cuda_gemm` optimizations were driven
by real np=4 and n=16 profiles on Leonardo — but **not one of those numbers is written anywhere a
maintainer would find it.** Reconstructed from code comments and commit bodies: max 30 orbitals
(benzene CAS(30,30)), M=3000 measured, **M=6000 at 16 ranks attempted and OOM'd**
([grow_gpu.cpp:620-623](src/qops/grow_gpu.cpp#L620-L623) — *"33 GB captive + 14 GB free < the
ML=6000 forming ctx"*), 4 ranks with recorded timings, 2 ranks in CI on 4-orbital H4. Every MPI
CTest gate is a correctness assertion at np=2; none times anything.

So the first deliverable of this part is not an optimization. It is a **baseline**: strong and weak
scaling at 1/2/4/8 GPUs on a system large enough to be representative, recorded somewhere durable.

### A. Instrumentation — the prerequisite

The merge closed the largest hole here (forming communication is timed again). What remains:

- **The Davidson collectives are still untimed.** The σ-allreduce
  ([cuda_davidson.cu:183](src/qops/cuda_davidson.cu#L183)) and the Krylov broadcast
  ([:244](src/qops/cuda_davidson.cu#L244)) are the *highest-frequency* communication in the
  algorithm — two O(n) collectives per Davidson iteration per bond — and they sit inside no
  profiling bracket. `BsPhase` has no comm slot, so their time lands in the matvec row's residual
  and **prints with a `[CPU]` label**. The host path is the same: `allreduce_dbv` is inside the
  untimed `mvbs` lambda ([dmrg_qops.cpp:704-707](src/qops/dmrg_qops.cpp#L704-L707)). A comm bucket
  here is the single highest-value profiling change left.
- **The broadcast counters are collected and never printed.** `gpu_bcast_bytes_total()` /
  `gpu_bcast_call_count()` are snapped into `ProfSnap` at
  [sweep_prof.cpp:77-78](src/qops/sweep_prof.cpp#L77-L78) and appear nowhere in
  `prof_emit_summary`. The volume half of the Davidson question is already measured — it just has
  no output row. With `DMRG_QOPS_NET_PROBE`'s measured rate as the denominator, printing it turns
  "is this run comm-bound?" into arithmetic. **~30 min for the row.**
- **The timing tree is rank 0's only** — [sweep_prof.cpp:136](src/qops/sweep_prof.cpp#L136):
  `if (rank != 0) return;`. Memory is already gathered per rank at
  [:104-110](src/qops/sweep_prof.cpp#L104-L110); mirroring that for time is what makes **load
  imbalance observable at all**. Today it is only inferable from rank 0 blocking inside `dec/share`
  or `bsmerge/sync`. Since `qops_pair_owner` balances pair *counts* and not pair *work*, and nothing
  measures the difference, this is the instrument the whole ownership design is currently missing.
  **~3 h.**
- **Silent slowdowns with no signal.** Losing the A/B stash to VRAM degrades gracefully
  ([09-gpu.qmd:70-72](docs/theory/09-gpu.qmd)) and costs gigabytes of PCIe per bond with no log
  line; the per-bond Davidson host fallback (item 6) is the same shape. Both are "correct and
  slow", the hardest failure to notice on a long run.

### B. The memory wall — what bounds system size

The code already states this, at [dmrg_qops.cpp:52-59](src/qops/dmrg_qops.cpp#L52-L59) and in the
capacity line at [sweep_prof.cpp:148-166](src/qops/sweep_prof.cpp#L148-L166): the replicated part
(`cre`/`des` + S + H) is duplicated per rank, ∝ K M², **the per-rank floor that determines how large
a system fits no matter how many ranks are added**. Adding GPUs buys A/B/P/Q capacity and 2-index
FLOPs; it buys nothing here.

Three replicated terms, only the first of which is documented:

1. `cre`/`des` + S + H — O(K M²). Note `des == creᵀ` exactly ([qops.hpp:171-172](include/qops/qops.hpp#L171-L172)),
   so it is 2× redundant *within* a rank as well as across them.
2. **The Davidson subspace `V` + `W` — `2·maxdim·n` doubles, full copy on every rank**
   ([cuda_davidson.cu:118-119](src/qops/cuda_davidson.cu#L118-L119)). At `dav_maxdim=40` this is
   frequently the VRAM peak, and it appears in no memory model in the docs. `dav_maxdim` is
   documented purely as a VRAM lever and never as the scale-out term it also is.
3. The integrals — full K⁴ per rank, **and materialized densely at least twice on the way in**
   (see B1 below).

### B1. Take the integrals packed — 8-fold, or at least 4-fold

Worth its own entry because it is the largest single replicated array, the fix is well-defined,
and **the waste is on our side of the boundary, not PySCF's**.

`Arr4 = ndarray<const double, ndim<4>, c_contig>`
([bindings_qops.cpp:48-64](src/qops/bindings_qops.cpp#L48-L64)) takes a **dense rank-4** array and
flat-`assign`s K⁴ doubles into `fd.h2e`; `FCIDUMP` then indexes it as a fully dense
`((p·K+q)·K+r)·K+s` ([fcidump.hpp:52-54](include/common/fcidump.hpp#L52-L54)). PySCF hands over a
4-fold-packed `(npair, npair)` ERI and is perfectly happy to — `ao2mo.restore(1, ...)` in
`_normalize_integrals` exists **purely to satisfy that signature**. Real symmetry is 8-fold for
the restricted case, so the dense form is ~8× larger than necessary.

Per rank, at session construction, that means PySCF's packed copy **plus** the dense numpy
expansion **plus** the C++ `fd.h2e` copy — the last two K⁴ each. At K = 100: ~800 MB apiece,
~1.6 GB per rank of pure duplication, on *every* rank, before a single block is allocated.

Three levels, in ascending order of work and payoff:

| | change | payoff |
|---|---|---|
| a | Consume the numpy buffer without copying into `fd.h2e` (or free the numpy array once copied) | halves the transient peak; no algorithmic change |
| b | Store 4-fold packed `(npair, npair)`, expand indices in `FCIDUMP::h2()` | 4× on the largest replicated array |
| c | Store 8-fold packed, restricted case | 8× |

The catch, and why this is not a half-day job: `FCIDUMP::h2()` is on the hot path of µ-term
assembly and comp-op forming, so replacing a flat multiply-add index with a packed lookup
(`ij = p>q ? p(p+1)/2+q : ...`) puts branches where there is currently arithmetic. It wants
measuring, not assuming — the honest version is (b) or (c) *plus* a benchmark showing forming did
not regress, and possibly a one-off unpack into the dense form only for the ranks/phases that
actually stream it. It is a `dmrg_common` change and touches both engines.

It also shrinks the item-1 broadcast by the same factor, though that is the smaller prize: the
broadcast is O(K⁴) once per solver call against a solve that is O(K³M²) per sweep, while this
memory sits resident for the whole run.

**Effort: ~1-2 days including the benchmark. Payoff: 4-8× on the single largest replicated
array — i.e. directly on the ceiling that produced the n16 BD=6000 OOM.**

That is the wall the n16 BD=6000 OOM hit. Candidate remedies, in ascending order of risk: take the
integrals packed rather than dense (**B1**, the best ratio for the least risk); drop the stored
`des` and regenerate at the read site (the serializer already does exactly this); distribute the
Davidson subspace; a shared-memory window for the replicated stores among ranks on one node.

### C. The Amdahl terms — what stays serial as GPUs are added

| what | evidence |
|---|---|
| **One dominant sector's `dsyev`** | [renorm_bs.cpp:154-158](src/qops/renorm_bs.cpp#L154-L158): *"measured @BD=3000 np=4: dec/eigh 74 s ≈ ONE dominant sector — a d³ owner split cannot divide a single dsyev"*. Irreducibly serial, on CPU, growing as M³. The two-tier scheme mitigates; it does not solve. A device `syevd` is the obvious move. |
| **Rayleigh–Ritz + CGS2** | O(n·k²) per iteration, on CPU, redundantly **on every rank** ([cuda_davidson.cu:187-238](src/qops/cuda_davidson.cu#L187-L238)). Deliberate ("as in the paper"), but it is per-iteration replicated work that grows with the subspace. |
| **Prediction** | [renorm_bs.cpp:387](src/qops/renorm_bs.cpp#L387), [:424](src/qops/renorm_bs.cpp#L424) — zero MPI, fully replicated. |
| **µ-term enumeration** | Every rank builds the identical full list at full size and then slices it ([comp_build.cpp:114-118](src/qops/comp_build.cpp#L114-L118)). |
| **The residual density imbalance** | [renorm_bs.cpp:178-179](src/qops/renorm_bs.cpp#L178-L179): the owner split *"balances d³, not the d²·M density share"*. |
| **build + grow ≈ 55% of wall, CPU-bound** | [cprof.hpp:6-7](include/common/cprof.hpp#L6-L7) at BD=1000 benzene. The largest single number here, and the one with the least visibility into how much of it is replicated versus distributed — which is precisely what the per-rank timing gather would answer. |

### D. Communication structure

- **There is no topology awareness.** The only node-level call in the codebase is
  `MPI_Comm_split_type` at [mpi.cpp:123](src/qops/mpi.cpp#L123), used *solely* to detect whether two
  ranks share a GPU — and its result is immediately collapsed into a global `MPI_Allreduce(MIN)` at
  [:133](src/qops/mpi.cpp#L133). **NCCL is therefore all-or-nothing across the whole communicator:
  one node with a device collision disables NVLink for everybody.** There is no intra/inter-node
  communicator split and no hierarchical reduce-scatter → allreduce, which is the standard shape for
  the σ reduction once a job spans nodes.
- **Davidson iteration count is the only lever on communication *count*** — `dav_maxdim`,
  `dav_rtol`, `dav_rtol_warm`, `dav_warm_sweeps`. Nothing in the docs frames them this way.
- **`async_ooc` is off by default** ([config.hpp:104](include/qops/config.hpp#L104)). At np>1 an
  unhidden disk wait on one rank stalls *every* rank at the next collective.

### E. Settle mode A

"The many-node mode" is asserted in five places with no data behind it, and its only >1-rank
exercise is a 4-orbital correctness test (`qops_sweep_gpu_modeA_mpi2`). Two facts complicate it:
mode A **disables the A/B host-offload** ([dmrg_qops.cpp:904-906](src/qops/dmrg_qops.cpp#L904-L906)),
so the mode intended for many nodes forgoes the largest per-rank RAM saving while doubling the
distributed store; and it is the one same-math gate that is *not* bit-identical (~1e-14 on energy).
Now that the ring is gone and mode B's forming is output-side communication again, the comparison is
at least well-posed. **Measure it at rank before trusting the label.**

### F. A knob that bypasses `QopsConfig`

`RING_NO_P` / `RING_NO_Q` were raw `getenv` reads bypassing `QopsConfig`; the ring removal took them
with it — confirmed gone. But the same merge introduced one in the same class:
**`DMRG_COMP_TRANSPOSE_TILED`** ([cuda_gemm.cu:1038-1042](src/qops/cuda_gemm.cu#L1038-L1042)), read
once into a function-local `static const bool`.

CLAUDE.md makes this an invariant — *every tuning knob goes through `QopsConfig`, never a scattered
`getenv()`* — precisely because such a gate is not in the broadcast POD, so a per-rank environment
difference is never corrected. Here the kernel's own comment argues the tiled and generic paths are
bit-identical (disjoint destinations, unchanged per-element accumulation order), so a per-rank split
would likely cost performance rather than correctness. That is worth **verifying rather than
assuming**, and either way the knob belongs in `QopsConfig` with a row in the api.md gate table.

### G. Collectivity is documented but not enforced — and PySCF makes it easy to break

[session.hpp:12-14](include/qops/session.hpp#L12-L14) states every measurement method is collective;
only 3 of 9 bindings say so in their docstring, and `docs/api.md`'s "every method" over-claims (the
accessors are not). There is no guard, no timeout, no agreement check on entry to any session
method. PySCF calls the RDM family from inside `mcscf` internals and `spin_square` conditionally on
`mc.verbose >= 4`, so **any rank-conditional branch in a driver — including a rank-0-only `if`
around printing — deadlocks the job.** This lands directly on top of item 7 (rank-0-only logging),
which is the first thing anyone will reach for at 8 ranks. `gpu_dmrg_scf.py`'s class docstring has
no MPI section at all.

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

## Contingency: if PySCF becomes the bottleneck at scale

Recorded as an option, not a plan. Nothing here is scheduled — the trigger would be PySCF's
mean field and AO→MO transformation dominating wall clock on an active space large enough that
the DMRG solve is no longer the expensive part.

The candidate is [MultiPsi](https://gitlab.com/MGDelcey/multipsi) (source on GitLab,
**LGPL-3.0-or-later** — the repo carries both `COPYING` and `COPYING.LESSER`, so GitLab's
detector reporting "GPL-3.0+" is the usual LGPL false alarm; using it as a library does not
make our code copyleft), an MCSCF layer on top of
[VeloxChem](https://github.com/VeloxChem/VeloxChem) (BSD-3-Clause). Conda only, `-c veloxchem
-c conda-forge`; not on PyPI. Docs: [manual](https://multipsi.github.io/manual/docs/intro.html),
[WIREs 2023](https://wires.onlinelibrary.wiley.com/doi/10.1002/wcms.1675).

**The interface fit is good, and cheap.** `McscfDriver.__init__` sets
`self.ci_driver = CIDriver(comm, "silent")` as a plain instance attribute and thereafter only
calls duck-typed methods on it — the same swap-by-assignment seam as PySCF's `mc.fcisolver`.
MultiPsi already ships `src/multipsi/dmrg_driver.py` (a `DMRG_Driver` wrapping pyblock2), so a
reference implementation of exactly this exists to copy. The whole contract is six methods, and
they line up with what the session already exposes:

| MultiPsi | ours |
|---|---|
| `_update_integrals(e_inactive, Ftu, tuvw)` | `kernel(h1e, eri, norb, nelec, ecore)` — the same triple; `Ftu` is the inactive Fock in the active MO basis, `e_inactive` includes the nuclear term |
| `compute(molecule, basis, orbital_space, n_states=1)` | `compute()` |
| `get_active_density` / `get_active_2body_density` / `get_active_1_and_2body_density` | `make_rdm1` / `make_rdm2` / `make_rdm12` |
| `print_states(...)` → `S2`, `natural_occupations` | `measure_s2()` + RDM eigenvalues |
| `__init__(comm=MPI.COMM_WORLD, ostream=None)` | `DMRGCI(comm=…)` |

Estimated ~250 lines mirroring `dmrg_driver.py`, 1-2 days with gates.

**What does not hold up is the usual motivation for the move.** VeloxChem's GPU support lives on
a separate `gpu` branch, not master, and its own
[install page](https://veloxchem.org/docs/installation/) scopes it: *"Not all features are
available in the GPU version. At the moment SCF and linear response calculations can be done
with the GPU version."* 239 CUDA/HIP files, real work (ERI Coulomb/exchange, Fock, XC,
one-electron integrals, gradients) — but the `gpu` tree has no `ao2mo` / `mo_transform` /
`mcscf`, so the MCSCF layer and the transformation that would feed us are CPU. The branch is
also badly diverged: master 4953 commits ahead, `gpu` HEAD 2025-09-23 against master's
2026-07-01, while MultiPsi's master (2026-06-26) tracks recent VeloxChem. "GPU everywhere" is
not the state of it today; re-check the branch before acting on any of this.

**Two limits are ours, not theirs.** `McscfDriver`'s loop is built around `n_states` + `weights`
and calls `get_active_1_and_2body_density(istate)` per state — this session holds **one** MPS,
ground state only, so we would plug in and immediately be unable to use the state-averaged
excited-state MCSCF that MultiPsi exists for. And `DMRG_Driver` selects `SymmetryTypes.SU2` for
a spin-restricted space; being SZ-only we are always the `SZ` branch. One convention needs
*measuring* rather than deriving: block2 needs `.transpose((0, 3, 1, 2))` to match MultiPsi's
`CIOperator.get_2dm`, and we emit PySCF's convention — `rdm_energy_residual` is the tool.

**The standing argument in favour**, independent of speed: MultiPsi's `DMRG_Driver` would give a
second independent DMRG cross-check (Block2, inside the same framework) next to `dmrg_mpo`,
which fits the layered-oracle discipline. Against: PySCF's FCI is our validation oracle
everywhere today, and MultiPsi is pre-release.

## Recommended order

| stage | items | effort | what it buys |
|---|---|---|---|
| ~~**minimum to flip multi-GPU on**~~ | ~~1 + 2 (3, 4 folded in)~~ | **DONE 2026-08-07** | a multi-rank answer that is trustworthy at all |
| **before a long run** | 5, 6, F | ~2 h | knowing which hardware actually ran it |
| **before anyone else uses it** | 7, 8, 9, G | ~half a day | readable output, a runnable launch, no accidental deadlock |
| **before optimizing anything** | A | ~half a day | a profile where communication is not labelled `[CPU]`, and imbalance is visible |
| **the baseline** | Part II opener | ~1 day | strong + weak scaling at 1/2/4/8 GPUs, written down |
| **then** | B, C, D, E | open-ended | the actual scale-out work, aimed by measurement rather than guess |

Items 1-4 decide whether a multi-rank number means anything, and they are now done and gated
(`pyscf_dmrgci_mpi2`). Item 1 was not theoretical: without it, N2/cc-pVDZ CAS(4,4) at 2 ranks
returned an energy 4.8 mHa wrong, at a bond dimension where it should have been exact.

**A is the hinge.** Every optimization in B-E is currently unmeasurable: the per-Davidson-iteration
collectives report as CPU time, and the timing tree exists only for rank 0. Tuning before A means
tuning against a profile that cannot show whether the run is comm-bound, imbalanced, or neither.
