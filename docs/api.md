# compop Python API and engine gates

The `_compop` module drives the complementary-operator DMRG engine
(arXiv:2311.02854): two-site sweeps, SZ = (N, 2S_z) sectors, block-sparse throughout,
device-resident matvec/renormalization with `gpu=True`, MPI operator parallelism via an
mpi4py communicator.

```python
import _compop as q
```

---

## The `Dmrg` session driver

The session separates the three concerns: the **constructor** fixes the system (integrals,
target sector) and the **computational parameters** (GPU/OOC/threads/scratch/communicator +
the engine gates); **`compute()`** takes the per-run parameters (bond dimension, sweeps,
warm-up seed), runs the DMRG and **retains the converged MPS** — on disk when `ooc=True`
(the pager scratch directory), in RAM otherwise; **measurements** then run on demand against
the retained state; **`cleanup()`** deletes the MPS (also happens on garbage collection).
The session holds at most ONE MPS: a new `compute()` drops the previous one first. The MPS
is not meant to outlive the Python script.

```python
drv = q.Dmrg(h1e, g2e, ecore, n_elec, two_sz,
             gpu=True, ooc=True, n_threads=16, gpu_device=rank, comm=comm,
             tuning={"dav_maxdim": 16})

e, dw = drv.compute(max_bond=2500, n_sweeps=8, warmup_bond=250, e_conv=1e-6,
                    noise=[1e-4]*4 + [1e-5]*2)  # optional: per-sweep noise schedule
s2  = drv.measure_s2()             # lazy shared measurement pass, cached
s1  = drv.orbital_entropy()        # same pass (spatial orbitals)
s1s = drv.spin_orbital_entropy()   # same pass (spin orbitals, 2·norb values)
# RDMs + everything built on them (lazy dedicated pass, cached; MPI-collective):
dm1a, dm1b = drv.make_rdm1()                 # pyscf make_rdm1s convention
dm2aa, dm2ab, dm2bb = drv.make_rdm2()        # pyscf make_rdm12s convention
dm1 = drv.make_rdm1(spin_traced=True)        # pyscf make_rdm12 convention, summed in the engine
dm2 = drv.make_rdm2(spin_traced=True)
s2_phys = drv.measure_s2(ab_ovlp=W)          # PHYSICAL active-space <S^2> for UHF orbitals (W = Ca.T@S@Cb)
mi  = drv.mutual_information()               # spatial orbital-pair MI (norb x norb, nats)
mis = drv.mutual_information(spin_orbital=True)   # spin-orbital MI (2*norb x 2*norb)
# Bond-dimension extrapolation: project the retained MPS DOWN step by step (no warm-up —
# the first sweep re-decimates to the new max_bond, the rest re-optimize) and collect the
# (energy, dw) pairs. project() also goes UP (a bond dimension grows ≤ 4x per sweep).
e2, dw2 = drv.project(max_bond=2000, n_sweeps=2, e_conv=1e-6)
e3, dw3 = drv.project(max_bond=1500, n_sweeps=2, e_conv=1e-6)
e4, dw4 = drv.compute(max_bond=1500, n_sweeps=2)   # compute = fresh run; drops the previous MPS
# Restart on a different Hamiltonian (rotated orbitals) reusing the MPS shape: the operator
# blocks are rebuilt, the isometries are the trial. project() keeps blocks + changes M;
# restart() keeps isometries + changes H. The CASSCF macroiteration path.
e5, dw5 = drv.restart(h1e_new, g2e_new, ecore, n_elec, two_sz, max_bond=1500, n_sweeps=4)
# Take an isometry chain built outside the engine — a CI/CISD starting guess, converted by
# python/gpu_dmrg/state/ci.py. Same trial start as restart(), but nothing needs to be retained first.
iso = drv.export_isometries()                                # or state.ci.dets_to_isometries(...)
e6, dw6 = q.Dmrg(...).trial_mps(iso, max_bond=1500, n_sweeps=4)
# They also persist: python/gpu_dmrg/state/io.py writes them block-sparse, so a trial start can
# outlive the process. state.io.save_isometries(path, iso, norb) / load_isometries(path).
# export_isometries() is a basis. For the retained state as a wavefunction — centre included,
# be contracted and measured — use export_state(); state.Mps.from_engine() assembles it.
mps = Mps.from_engine(drv)                           # origin 'engine', to_fcivec() works
# <a|b> in the engine: runs, stored states, or one of each.
ov = drv.overlap(drv, Mps.load('d500.mps.npz').export_state())     # also Mps.overlap(other)
drv.cleanup()
```

Orbital reordering — the engine chooses the chain order, permutes the integrals into it and
hands every orbital-indexed result back in **your** orbital order:

```python
drv = q.Dmrg(h1e, g2e, ecore, n_elec, two_sz, gpu=True, reorder="fiedler")   # or "fiedler-mi", or [2, 0, 3, 1]
drv.order()                     # site k holds orbital order()[k]; None with reorder="off"
e, dw = drv.compute(max_bond=1000, n_sweeps=12)
dm1a, dm1b = drv.make_rdm1()    # in the caller's orbital order, like every other measurement
```

`two_sz` defaults to 0. UHF (spin-unrestricted) constructor — separate α/β one-electron blocks and αα/αβ/ββ
two-electron blocks, chemist notation (`g2e_ab`: electron 1 = α, electron 2 = β):

```python
drv = q.Dmrg(h1e_a, h1e_b, g2e_aa, g2e_ab, g2e_bb, ecore, n_elec, two_sz, gpu=True, ...)
```

Multi-rank: the constructor and **every** session method are collective — all ranks of the
run's communicator call them in the same order (`compute`, the measurements and `cleanup`
contain collectives). The constructor and `restart()` make **rank 0's integrals every rank's**:
each rank passes the integrals it derived (they may differ in the last bits, or by more), the
engine checks that the ranks agree on the active space (orbital count, restricted or
unrestricted, `n_elec`, `two_sz`, array sizes) and raises on every rank if not, then broadcasts
rank 0's one- and two-electron blocks (all three ERI blocks for UHF) and `ecore` into its own
copy. The caller's arrays are never written. The `reorder` settings are rank 0's too, and so is
the order they produce.

### Constructor parameters (computational)

| kwarg | type (default) | meaning |
|---|---|---|
| `gpu` | bool (env `COMPOP_GPU`) | device-resident matvec + renormalization; falls back to CPU when no device is present |
| `ooc` | bool or None (env `COMPOP_OOC`) | page renormalized blocks to disk (out-of-core operator streaming); also where the retained MPS lives. `None`: `COMPOP_OOC` decides, in memory without it |
| `profiling` | int 0–3 (0) | 0 silent · 1 per-sweep summary tree · 2 + per-bond blocks (`##### Bond`, `[bondT]`, `[vram]`, `[pqform]`) and, above one rank, the fill of the completed P/Q and comp-S forming regions (`[fill]`: per forming call, ahead of its bond's block, the blocks of the completion's layout that are nonzero and the share of its volume a layout of only the sector pairs, or comp-S slot classes, with a nonzero block or a source block would carry; the sweep's sums in the summary tree; one more host reduction per call) · 3 + deep debug (plan signatures, arena stats). U(1) and SU(2) runs print the same summaries; an SU(2) run adds `[su2]` lines per bond and per sweep with the bond dimension in multiplets and in states. Above one rank the per-sweep summary also prints `[solve]` (per step of the bond solve, the latest rank's excess over the mean summed over the bonds; the σ reduce time per rank, the rank with the least, how much of the mean the spread of the apply times explains and the ranks with the longest applies; the spread of the hosts' wall clocks right after a barrier) and `[growload]` (the grow's projection GEMM work per rank by operator family, min/mean/max) |
| `n_threads` | int (OMP_NUM_THREADS) | OpenMP threads per rank |
| `gpu_device` | int or `"auto"` (env `COMPOP_GPU_DEVICE`, else −1) | device index for this process; −1 = the runtime default (device 0 of the visible set); `"auto"` = one card per rank on each node, chosen by the engine (`local_gpu_device()`): −1 with one rank, else the rank's index among the ranks on its node, or 0 when it sees exactly one device (a launcher that masks each rank to its own card). With `"auto"` and `gpu=True` above one rank, the start of a run checks that every rank holds its own card, comparing PCI bus ids, and raises on every rank when an ordinal is past the visible set, two ranks hold the same card, or (beside other ranks) a rank cannot name its card. An explicit index is a placement decision and is not checked |
| `gpu_chunk_doubles` | long (0 = adaptive) | explicit U/V stage-buffer budget per buffer (doubles); overrides the adaptive VRAM split |
| `plan_batch` | int (0 = 32768) | matvec plan build batch (host-RAM bound of the per-term transient) |
| `sym` | str (`"u1"`) | Symmetry of the renormalized bases (`COMPOP_SYM`): `"u1"` = the Abelian (N, 2Sz) labels — unrestricted integrals select their UHF variant by themselves; `"su2"` = spin-adapted (N, S) multiplets, restricted integrals only. In `"su2"` mode `two_sz` is **2·S** (the total spin of the target multiplet, not a projection) and `max_bond` counts **multiplets**. The measurements read the retained state exactly: for S > 0 the measurement sweep keeps the state's whole multiplet rank, which can exceed `max_bond` on one side. It runs on the device, out of core and on several ranks like the Abelian solve; noise is not spin-adapted yet and refuses the mode rather than silently running the Abelian solve. `export_isometries()`, `save_isometries()`, the checkpoints, `trial_mps()` and `trial_isometries()` carry the spin-adapted chain: a state dict with `sym="su2"`, which a U(1) session refuses, as an SU(2) session refuses a U(1) chain (a CI starting guess is one). Orbital reordering works as in U(1), except `"fiedler-mi"`, whose probe needs the two-orbital information |
| `scratch_dir` | str (env `COMPOP_SCRATCH` → `TMPDIR` → `.`) | OOC scratch root; a unique `host_pid_token` subdirectory is created inside |
| `tuning` | dict (None) | engine gates by name — the full table below. Applied last (wins over the environment and the explicit kwargs) |
| `comm` | mpi4py comm / int (None) | MPI communicator (or Fortran handle); None = `MPI_COMM_WORLD`; a 1-rank communicator is the serial case. The session's calls run on it, so sessions on different communicators (one on all ranks, one on `COMM_SELF` of one rank) do not disturb each other |
| `reorder` | str or list[int] (`"off"`) | the chain order. `"off"`: the integrals' own order, bit-identical to a session without the feature. `"fiedler"`: the Fiedler order (`fiedler_order()`, its direction along the integrals' order) of the exchange matrix `exchange_interaction_matrix()` of the integrals, chosen at construction. `"fiedler-mi"`: the Fiedler order of the spatial mutual information of a probe solve, run at the first `compute()` (or `resolve_order()`). A list: that permutation, site k holds orbital `order[k]` — how a kept order is reused. The integrals (here and in `restart()`) are permuted inside; RDMs (spin blocks and spin-traced), `orbital_entropy`, `spin_orbital_entropy` and both `mutual_information`s come back in the caller's orbital order, and `measure_s2(ab_ovlp=W)` takes `W` in it. The retained MPS, `export_isometries()`, `export_state()`, `save_isometries()` and the checkpoints stay in site order; `export_state()` and the saves record the order. Fixed for the session's lifetime |
| `reorder_probe_bond` | int (0) | the `"fiedler-mi"` probe's bond dimension; 0 = `max(16, max_bond // 8)` of the solve that runs it, never above that `max_bond` |
| `reorder_probe_sweeps` | int (8) | the probe's sweep budget |
| `reorder_probe_e_conv` | float (1e-5) | the probe's `e_conv`. Its warm-up and noise schedule are those of the `compute()` (or `resolve_order()`) that runs it |
| `nroots` | int (1) | the roots of the target sector to solve for, in energy order, at most 10: state-averaged two-site DMRG over one isometry chain. One root is the ground-state run, bit-identical to a session without the option. More are solved together at every bond by a block Davidson (one Davidson `rtol` for all roots; a root below it stays in the subspace but adds no direction; the subspace holds at least 3·`nroots` vectors, `dav_maxdim` raised to it), and one matvec apply takes several roots at once (as many as fit next to the subspace, else fewer; the device Davidson falls back to the host one as for one root). A cold start seeds root i from the i-th lowest diagonal entry; warm starts are kept at the half-start bonds only. `compute()` returns the state-averaged energy and stops on the largest change of a root energy (`e_conv`). A warning on stderr names a half whose Ritz value above the highest root came within 1e-4 Ha of it, and at the run's end one solve for one root more at the bond the final state sits on warns when that root lies within 1e-4 Ha of the highest (near-degenerate at the cut, see [Several roots](#several-roots)). `restart(nroots=)` changes the count. U(1) roots carry no spin filter: a target of 2Sz = 0 holds every S, and `measure_s2(root=)` tells them apart |
| `weights` | list[float] (equal) | the roots' weights in the state-averaged density matrix, one per root, finite and not negative; the engine normalizes them to sum 1 |
| `distribution` | str or None (env `COMPOP_DIST2D`, else `"1d"`) | how a run spreads over its ranks: `"1d"`, one map over all ranks; `"2d"`, the ranks as a grid of rows × `dist2d_cols` columns (the `dist2d` gate, see [MPI transport](#mpi-transport)) |
| `dist2d_cols` | int or None (env `COMPOP_DIST2D_COLS`, else 0) | the columns of the 2D grid; 0 = the ranks per host |

### Methods

| method | returns | meaning |
|---|---|---|
| `order()` | list[int] or None | the chain order: site k holds orbital `order()[k]`; `None` with `reorder="off"`. Raises while a `"fiedler-mi"` order is still to be chosen |
| `resolve_order(max_bond, warmup_bond=0, noise=[])` | None | choose a `"fiedler-mi"` order now: the probe solve (at `reorder_probe_bond`, or `max(16, max_bond // 8)` capped at `max_bond`, with this warm-up and noise schedule), then the Fiedler order of its mutual information. A no-op once the order is fixed. `compute()` does it itself; call it before building isometries for `trial_mps()`, which takes them in site order. Running the probe drops a retained MPS |
| `compute(max_bond, n_sweeps, warmup_bond=0, e_conv=0.0, noise=[], e_conv_min_sweeps=0)` | (float, float) | run the DMRG, retain the MPS. **One sweep = one direction** (the Block2/Focus convention): sweeps alternate forward/backward starting forward, so a full round trip is 2 sweeps and the run may end on either chain end. Returns `(energy, discarded_weight)` — the lowest sweep energy (incl. `ecore`, with several roots the state-averaged one Σᵢ wᵢ Eᵢ at its bond, whose root energies `energies()` holds) and the FINAL sweep's max discarded weight (Σ of the density-matrix eigenvalues not kept, normalized — the pair a bond-dimension extrapolation needs). `warmup_bond` caps the warm-up seed dimension (0 = `max_bond`). `e_conv > 0` = energy convergence criterion in Ha: stop once \|dE\| between sweeps of the same direction drops below it for both directions (`n_sweeps` becomes the MAXIMUM; the per-sweep dE is printed in the profiling summary, and a warning is logged when the criterion is never met). `e_conv_min_sweeps`: at least this many sweeps run before `e_conv` may stop the run. `noise` = per-sweep perturbative-noise amplitudes — the escape from non-global two-site fixed points; see [the schedule section](#the-perturbative-noise-schedule-noise) below |
| `project(max_bond, n_sweeps, e_conv=0.0, noise=[], e_conv_min_sweeps=0)` | (float, float) | project the retained MPS to a DIFFERENT bond dimension (up or down) and re-optimize: resumes sweeping from the retained state — no warm-up, starting on whichever chain end the previous run finished; the first sweep's per-bond decimation performs the projection, the remaining sweeps re-optimize (a bond dimension grows by at most 4× per sweep, so large increases need several). The projected state REPLACES the retained MPS; returns `(energy, discarded_weight)` and honors `e_conv` and `e_conv_min_sweeps` like `compute()`. Throws without a retained MPS. WARNING: projecting UP preserves the current basin — without a `noise` schedule it is only sound from a state already known to be converged (see the schedule section below) |
| `restart(h1e, g2e, ecore, n_elec, two_sz, max_bond, n_sweeps, e_conv=0.0, noise=[], nroots=None, weights=None)` | (float, float) | restart on **new integrals**, reusing the retained MPS's isometries as the warm-up seed. The renormalized operator blocks are rebuilt from the new Hamiltonian — they must be, they were renormalized against the old one — so only the MPS *shape* carries over. This is the CASSCF macroiteration path: after an orbital rotation the correlation structure barely moves, so the previous isometries beat a cold warm-up, and the trial warm-up is itself cheaper (it skips the per-site block-Hamiltonian eigensolve that dominates a cold one). Contrast `project()`, which keeps the blocks (same Hamiltonian, different bond dimension). The active space (`norb`/`n_elec`/`two_sz`) must match the retained MPS, and the restricted/unrestricted flavour cannot change; a UHF overload takes the same α/β blocks as the constructor. The integrals are in the caller's orbital order and go through the session's `order()`. Returns `(energy, discarded_weight)` like `compute()`. Throws without a retained MPS. `noise` is `compute()`'s schedule and matters more here: a trial start begins inside the previous state's basin by construction — the point when the orbitals barely moved, a liability when the retained state was itself trapped. `nroots` changes the session's root count from this run on, with `weights` (`None`: equal ones), and `weights` alone the weights of the current roots. Both are checked before the session is touched. The first min(old, new) retained roots seed the run and the others start cold (see [Several roots](#several-roots)) |
| `export_isometries()` | dict | the retained MPS's environment isometries, sites 1..norb−2: a state dict (see [The state dict](#the-state-dict)) in the right gauge without a centre — an isometry chain. Read-only. `gpu_dmrg.state.io.save_isometries()` writes it to a file and `gpu_dmrg.state.Mps.from_isometries()` wraps it — named for what it holds, and `origin='engine-env'`, which is why that object refuses to be measured: sites 1..norb−2 are the environment isometries, not a state. In `sym="su2"` it is the spin-adapted chain (`sym="su2"` in the dict), which `trial_mps()` of a spin-adapted session takes and `gpu_dmrg.state.Mps`, a U(1) MPS, does not hold. For the state use `export_state()`, not this plus a centre: the centre spans orbitals 0 and 1, so a state's site 1 is the centre while site 1 here is an isometry onto the truncated basis of orbitals 1..norb−1 — the two do not compose. Throws without a retained MPS |
| `save_isometries(dir)` | None | the retained MPS's environment isometries in their stored **block-sparse** form, one file per site under `dir` (each with a header: magic, format version, symmetry, side and site); the retained state in `centre.bin` when it sits at bond 0, where the environment chain holds it (the last run ended backward: an even `n_sweeps`); and a text `manifest` written last: `compop-isometries 3`, then `sym`, `norb`, `target` (`n_elec`, `two_sz`), `side` (`env`/`sys`), `centre` (the roots in `centre.bin`, 0 without one), the last run's energy record — `energy` (or `none`), `energies` (its roots' energies), `weights`, `max_bond` and `integrals` (a 64-bit hash of the integrals, hex) — and `order` (the orbital each site holds), one per line, the energies with 17 significant digits. The directory is replaced as a whole. The restart point of a run longer than one job. Saves of an earlier format are refused with the version they carry, not read. Only rank 0 writes; not collective. Throws without a retained MPS |
| `set_checkpoint(dir)` | None | checkpoints for the runs that follow: after every half of a solving sweep, rank 0 saves the isometries that half produced to `dir`, the environment isometries after a backward half (as `save_isometries()` does) and the system isometries after a forward one, in `save_isometries()`'s format. Each save also holds the half's final state (`centre.bin`, at bond 0 after a backward half and at bond norb−2 after a forward one, the bond the next half starts on) and the run's lowest energy so far. A job stopped at its time limit keeps every completed half, and `trial_isometries(dir, ...)` continues from it. `""` turns them off |
| `trial_isometries(dir, max_bond, n_sweeps, e_conv=0.0, noise=[])` | (float, float) | `trial_mps()` from `save_isometries()`'s or a checkpoint's files: every rank reads them (a shared file system). The manifest has to describe this session — the orbital count, the target, the symmetry and the orbital order (a reordered save continues in a session built with `reorder=` its recorded order) — and the chain is checked like `trial_mps()`'s. The run continues where the saved one stopped: from an environment chain it rebuilds the right blocks and starts with a forward half, from a system chain (a checkpoint after a forward half) it rebuilds the left blocks and starts with a backward half. A saved state seeds the first bond's Davidson, so a run split by a checkpoint repeats the uninterrupted run's sweeps (its roots: the first min(saved, `nroots`) seed, the others start cold); without one the first bond starts cold. On the saved run's integrals (the same hash), weights and `max_bond` the run continues that run, and the energy it returns, `energies()` included, is the lowest over both parts, so that a split run reports the uninterrupted run's energy; otherwise, or from a save without a record, the run's own. `sweep_energies()` lists the continued sweeps only |
| `export_state(root=0)` | dict | root `root` of the retained MPS as a **state**: `export_isometries()` gives a basis, this carries the two-site centre as well, so what comes out can be contracted and measured outside the engine. A state dict (see [The state dict](#the-state-dict)) plus `reorder`, the setting that chose `order`. A sweep half updates one side and leaves the other belonging to the previous half, so the gauge follows the parity of `n_sweeps`: `"right"` (even, ended backward) gives the centre over sites 0, 1 and the environment isometries 2..norb−2, `"left"` (odd, ended forward) the system isometries 1..norb−3 and the centre over sites norb−2, norb−1. Exact because a retained centre always sits at an end, where the side not exported is empty rather than stale — a centre elsewhere is refused rather than projected. The two chain-edge sites are the identity onto the site basis and carry no blocks. `python/gpu_dmrg/state/mps.py`'s `Mps.from_engine()` assembles the dense right-canonical MPS, re-gauges the left gauge and is what you should normally call. In `sym="su2"` the state comes out as the U(1) MPS of its 2Sz = 2S member (the engine uncouples it), so `Mps.from_engine()` and its `dets()` read that member, and `overlap()` reads a spin-adapted session the same way; the uncoupling refuses spins beyond the range where its Clebsch-Gordan coefficients keep their precision (2S ≤ 160 next to a spin of at most 1 or for the highest member, 2S ≤ 20 otherwise). Throws without a retained MPS |
| `export_states()` | list[dict] | every root of the retained MPS, in energy order, as `export_state(root)` gives it: one state dict per root over the same isometries (the dicts share the isometry arrays) |
| `trial_mps(chain, max_bond, n_sweeps, e_conv=0.0, tol=1e-10, noise=[])` | (float, float) | take an isometry chain built **outside** the engine — a state dict without a centre, `export_isometries()`'s or `gpu_dmrg.state.Mps.isometries()`'s (the CI/CISD starting guess). Same trial start as `restart()` (the blocks are built by the warm-up against this session's integrals; only the isometries are taken), but nothing needs to be retained first, so this works on a fresh session. The warm-up **adopts** each isometry rather than deriving one, so their bond dimensions are the warm-up's environment block dimensions — `warmup_bond` does not apply on this path, and the incoming bond dimension is what the run starts at. The sweeps still run at `max_bond`. A right-gauge chain rebuilds the right blocks and starts forward, a left-gauge one the left blocks and starts backward. The chain is checked before anything is touched — the bond tables and labels, every entry finite, every isometry orthonormal to `tol`, for the dense layout also no weight outside the allowed blocks, this session's orbital count, symmetry and (when recorded) orbital order — and a bad one raises instead of renormalizing against a mislabelled basis. Drops a previously retained MPS like `compute()`. Under MPI every rank must pass the same chain (checked). The chain is in site order (`order()`), so a `"fiedler-mi"` session needs `resolve_order()` first. Measured on LiH/STO-3G: a CISD start lands within 5.4e-06 of FCI after one sweep, where the best cold start at the same bond dimension is 2.5e-03. `noise` is `compute()`'s schedule: a trial MPS chooses the starting basin, it does not give the sweeps a way to leave one, so the two compose rather than substitute |
| `overlap(a, b, gpu=None, tol=1e-10)` | float | ⟨a\|b⟩ of two MPS, computed in the engine on its block-sparse form (the isometries and the centre, never densified). Each of `a` and `b` is a `Dmrg` (its retained state, read in place, OOC included) or a state dict with a centre (`export_state()`, `Mps.export_state()`) — so two runs, two stored states, or one of each. On this session's device when it has `gpu=True` and one is present, else host BLAS; `gpu=` overrides. Signed, not normalized. Different `(N, 2Sz)` gives 0; different orbital counts, or two recorded orbital orders that differ (a session's own `order()` included), raise. A state dict is checked first (as for `trial_mps()`; for the dense layout also any entry outside its sector above `tol`). Not collective |
| `measure_s2(ab_ovlp=None, root=0)` | float | ⟨Ŝ²⟩ of root `root` of the retained MPS (spin-contamination check; log also prints S from S(S+1)=⟨S²⟩); a root other than 0 is read from its RDMs (`make_rdm2(root=)`) in the convention below. **Without `ab_ovlp`**: the inexpensive sweep-pass value in the same-spatial-basis convention Ŝ₊ = Σᵢ a†ᵢαaᵢβ (identical to Block2's native spin-square MPO — verified); NOT physical for **UHF orbitals** (Cα ≠ Cβ). **With `ab_ovlp` = the α/β active-MO overlap W = CαᵀS_AO Cβ** (norb×norb, the caller's orbital order; another shape raises `ValueError`): the PHYSICAL ⟨Ŝ²⟩ of the active space via the RDM contraction (pyscf `spin_square_general` port; gated exactly against UHF-FCI). With a core, `gpu_dmrg.spin_square(mc)` adds the core and the core-active terms |
| `make_rdm1(spin_traced=False, root=0, average=False)` | (ndarray, ndarray) | spin-resolved 1-RDMs `(dm1a, dm1b)`, norb×norb, pyscf `make_rdm1s` convention `dm1[p,q] = ⟨a†_q a_p⟩`. Lazy dedicated exact pass over the retained MPS, cached until the next `compute()`/`project()`/`cleanup()`. `spin_traced=True` returns one array, `dm1a + dm1b` (pyscf `make_rdm1`). `root` picks a root of a several-root state (every root is measured in the same pass), `average=True` gives the state-averaged RDMs Σᵢ wᵢ of every root's, computed in the engine with `weights()` |
| `make_rdm2(spin_traced=False, root=0, average=False)` | (ndarray, ndarray, ndarray) | spin-resolved 2-RDMs `(dm2aa, dm2ab, dm2bb)`, norb⁴, pyscf `make_rdm12s` convention `dm2ab[p,q,r,s] = ⟨a†_pα a†_rβ a_sβ a_qα⟩` — feed `pyscf.fci.spin_op.spin_square_general` directly. Same pass/cache. Element-wise gated against pyscf FCI (RHF + UHF); energy reconstruction Σh·γ + ½Σg·Γ = E is a suite gate. `spin_traced=True` returns one array, the spin-traced 2-RDM `dm2aa + dm2bb + dm2ab + dm2ab.transpose(2, 3, 0, 1)` (pyscf `make_rdm12`), summed in the engine in that order; every mode (U(1), UHF, SU(2)). `root` and `average` as for `make_rdm1()` |
| `mutual_information(spin_orbital=False)` | ndarray | orbital-pair mutual information I_pq = ½(S1_p + S1_q − S2_pq), nats, diagonal 0 (the Block2/QCMaquis convention — gated exactly against the mode-reordering partial trace == Block2 `get_orbital_entropies`). `spin_orbital=True`: 2·norb × 2·norb over spin orbitals (index p·2+s, s: 0 = α), assembled exactly from the RDMs. Spatial needs an extra exact pass (renormalized transition operators) |
| `orbital_entropy()` | list[float] | single-orbital von-Neumann entropies per SPATIAL orbital (nats) |
| `spin_orbital_entropy()` | list[float] | single-orbital entropies per SPIN orbital (2·norb values, index `i*2+s`, s: 0 = α, 1 = β) |
| `discarded_weight()` | float | the last `compute()`'s final-sweep max discarded weight (same value the tuple returned) |
| `energies()` | list[float] | the last `compute()`'s root energies (incl. ecore) at its bond of the lowest state-averaged energy, in energy order; `compute()` returns their weighted sum (the energy for one root). Empty before any |
| `weights()` | list[float] | the weights of the last `compute()`'s roots, normalized |
| `sweeps_done()` | int | sweeps the last `compute()` actually executed (< `n_sweeps` on early convergence) |
| `sweep_energies()` | list[float] | the last `compute()`'s executed sweeps, each its lowest state-averaged bond energy (incl. `ecore`), in order; `compute()`'s energy is the lowest of them, except where a resumed run's first sweep (`project()`) solves in mixed bases and does not count, and where `trial_isometries()` continues a saved run, whose energy is the lowest over both parts. A run from a save lists its own sweeps only. Empty before any |
| `converged()` | bool | whether the last `compute()` met its `e_conv` criterion (`False` when `e_conv` was off) |
| `cleanup()` | — | drop the retained MPS (frees RAM, removes the scratch directory) |
| `has_mps()` | bool | whether a converged MPS is currently retained |
| `can_restart(norb, n_elec, two_sz, sym="u1", uhf=False, order=None)` | bool | whether `restart()` may reuse the retained MPS for a solve of this active space, target (`two_sz` is 2S for `sym="su2"`), symmetry, integral flavour and orbital order (`None` and the identity are the same order). The retained MPS records what it describes; a different order would make every isometry describe another orbital with the dimensions still lining up, which the run cannot detect. `False` without a retained MPS. What `DMRGCI.mps_restart` asks |

The discarded weight is also logged: per sweep in the summary (`Discarded weight …  (max over
this sweep's decimations)`) and per bond in the `[bondT]` line (`· dw 1.23e-04`, profiling ≥ 2).

⟨Ŝ²⟩ and the orbital entropies share one lazy pass over the retained MPS (run on the first
call, cached until the next `compute()`/`cleanup()`); the RDM family shares a second, exact
pass.

### The perturbative-noise schedule (`noise`)

Two-site sweeps have **fixed points that are not the ground state**: configurations where
every local two-site solve is already optimal given its neighbours. They are reached
silently — the energy is variational, ⟨Ŝ²⟩ can be correct, the RDMs reconstruct the energy,
and the discarded weight can be exactly 0 (a lossless representation of the wrong state).
Neither more sweeps, nor a tighter `e_conv` or `dav_rtol`, nor a bond-dimension ramp can
leave such a point (issue #5 measures all of them). The `noise` schedule is the escape:

```python
e, dw = drv.compute(max_bond=2000, n_sweeps=20, e_conv=1e-9,
                    noise=[1e-4]*4 + [1e-5]*2)   # sweeps 7+ run noise-free
```

Sweep *s* runs with amplitude `noise[s]` (relative to tr ρ); sweeps beyond the list run
noise-free. The **final sweep always runs noise-free**: every run (`compute`, `project`,
`restart`, `trial_mps`, `trial_isometries`) cuts a schedule of `n_sweeps` entries or more to its
first `n_sweeps − 1` and says so once per process on stderr; amplitudes must be finite and ≥ 0
(`ValueError` otherwise). `fit_noise_schedule()` (module helpers) applies the same rule, or refuses
a schedule that does not fit. A noisy sweep perturbs the optimization in two places, both scaled by the
amplitude — the traps come in two mechanisms:

- **Density enrichment.** Every decimation mixes the per-operator channel densities
  Σ_O tr_env[(O⊗1)Ψ][(O⊗1)Ψ]ᵀ into ρ, over the consumed block's stored operators
  ({cre, des, S, A, B, H}) — the complementary S and pair A/B carry the integral weights,
  which point the injected directions along H. The kept basis grows into directions the
  trapped state never populates (the summed σ = H·Ψ would be useless here: its density is
  ∝ ρ at Davidson convergence and changes no eigenvector).
- **Guess jitter.** The transported guess of a trapped sweep is an (almost) exact excited
  eigenvector of the bond's H_eff: its residual is ~0, so the Davidson accepts it without
  ever expanding toward the lower root — this half of the trap survives ANY density-side
  term, even at a bond whose two-site space is complete. A hash-indexed, sector-conserving
  jitter of the guess makes the residual nonzero; the subspace minimum is then free to
  leave the root.

`noise_jitter` (the gate table below) drops the second half and keeps the first, which is
block2's noise model. Measured on the trapped cells, the two halves are not symmetric: on the
OH band the density half alone stays on the noiseless trap and only the jitter escapes, on O2
bd = 8 the density half leaves the excited state but stops short of CASCI — and the jitter also
causes the one known regression, issue #15's quintet, because it conserves only `(N, 2Sz)`. Numbers in `docs/pyscf.qmd` §"A cell where the schedule
makes things worse".

Rules of thumb:

- **The schedule must decay to zero well before the last sweeps** — a noisy sweep's energy
  and discarded weight are not final-quality, and the summary flags them
  (`Sweep 3/20 (forward, noise 1e-04)`). `[1e-4]*4 + [1e-5]*2` is a reasonable default; on
  a state suspected trapped, start a decade higher.
- **Deterministic.** There is no RNG state anywhere — the perturbations are operator- and
  hash-built, so the same schedule reproduces bit-identically (at a fixed thread count, the
  engine-wide rule).
- **`e_conv` cannot cut it short.** The criterion compares sweeps of the same direction and two noisy
  ones can coincide — measured: the OH cell below stopped at sweep 2 of an 8-entry schedule
  at every `e_conv` down to 1e-10, retaining a perturbed state and never running six of the
  amplitudes. The convergence test now requires BOTH endpoints of its dE to be noise-free, so
  the earliest sweep that can converge is `len(noise) + 2` (1-based). `n_sweeps` still can:
  budget it above the schedule with room for the clean sweeps to converge in.
- **Cost.** The density enrichment shows as its own `noise (channels)` row under `decimate`
  in the profiling tree and only runs on noisy sweeps. An untrapped run pays a few sweeps of
  convergence for the insurance; on a CAS(41,40) production case the noise run also came
  back with a markedly more consistent RDM energy reconstruction at the same discarded
  weight.
- **Ramps.** Projecting UP preserves the current basin, and a bond-dimension ramp without
  noise can lock in a trap that a cold start at the target bond dimension avoids — give
  upward `project()` steps a short schedule.
- **Trial starts need it most.** `restart()` and `trial_mps()` take the same argument. Both start
  the sweeps inside a basin chosen by the incoming MPS — the point of a trial start when the
  orbitals barely moved, a liability when it came from a trapped run or from a CI
  vector that resembles one. A trial CHOOSES a basin; only the schedule can leave one.

The regression gate is `tests/python/test_noise_escape.py`: the issue's OH CAS(6,7) ladder
reaches CASCI at every bond dimension of the trapped band, the same schedule reproduces to the
bit, the OH band escapes only with the jitter, a noiseless run that sits on an exact excited
eigenstate (O2 bd = 8) must leave it, and `e_conv` cannot stop a run before its schedule has run
out. The same file gates the
PySCF side (`DMRGCI.noise`), including that the schedule survives the `ci_guess` path.

A schedule is not universally an improvement — one measured cell converges to a quintet with
one and to the correct singlet without (issue #15). `noise` is off by default; on a cell whose
answer matters, run it both ways and compare ⟨S²⟩ as well as the energy.

---

### Several roots

```python
drv = q.Dmrg(h1e, g2e, ecore, n_elec, two_sz, gpu=True, nroots=4, weights=[2, 1, 1, 1])
e_sa, dw = drv.compute(max_bond=1000, n_sweeps=10, e_conv=1e-7)
drv.energies(), drv.weights()            # the four root energies in energy order, weights [0.4, 0.2, 0.2, 0.2]
dm1a, dm1b = drv.make_rdm1(root=2)       # root 2's RDMs, every root measured in the same pass
sa1 = drv.make_rdm1(spin_traced=True, average=True)   # the state-averaged RDMs, Σᵢ wᵢ of the roots'
s2 = [drv.measure_s2(root=i) for i in range(4)]       # tells the spins of a U(1) run apart
states = drv.export_states()             # one state dict per root over the same isometries
e2, dw2 = drv.restart(h1e_new, g2e_new, ecore, n_elec, two_sz, max_bond=1000, n_sweeps=6, nroots=2)
```

- The roots: up to 10 roots of the target sector in energy order, solved state-averaged over one
  isometry chain. The weights enter the averaged density matrix of the decimation and the
  averaged energy and RDMs. The engine normalizes them, and equal weights are the default.
- The energies: `compute()` returns the state-averaged energy Σᵢ wᵢ Eᵢ at the bond of the lowest
  averaged energy of the run, and `energies()` the root energies at that bond.
- The RDMs: `make_rdm1(root=)` and `make_rdm2(root=)` are one root's (the engine's
  `Session::rdms(root)`), `average=True` the averaged ones formed in the engine (`Session::sa_rdms()`).
  `measure_s2(root=)` reads root 0 from the sweep pass and any other root from its RDMs, in the
  same convention. The orbital entropies and the mutual information describe root 0.
- Restart with another count: `restart(..., nroots=k)` reuses the isometries and the first
  min(k_old, k) retained roots, the others start from the cold seeds, and out of core the warm
  starts of roots the run no longer has are removed from the scratch. `compute()` runs the
  session's count, set at construction or by the last `restart()`.
- The near-degeneracy warning: when the Ritz value above the highest root comes within 1e-4 Ha
  of it, the half prints `[compop] warning: sweep … the root above the k solved ones lies … Ha
  above the highest at bond … (near-degenerate at the cut)`. The averaged state then depends on
  which member of the near-degenerate pair the solve keeps, so the averaged RDMs are not unique.
  Move the cut (one root more or fewer). The warning is a hint, not a test of the cut: the Ritz
  value above the roots estimates the next eigenvalue only as far as the Davidson subspace has
  seen that state. It needs a converged subspace of more than k vectors, so a warm-started bond
  that converges in its first iteration reports nothing, and a partner the solve never mixes in,
  such as the second member of a degenerate pair of another spatial symmetry, leaves the run
  silent. A run of N2/6-31G CAS(8,8) whose three roots end inside a degenerate Π pair prints it
  on two ranks and not on one. Compare the root energies with a run of one root more when the cut
  matters.
- The check at the run's end: after the last sweep the bond the final state sits on is solved
  once for k + 1 roots, and a root k + 1 within 1e-4 Ha of root k prints `[compop] warning: the
  root above the k solved ones lies … Ha above the highest at the final bond …`; with
  `profiling ≥ 1` the gap is printed either way. The sweeps are unchanged. The solve sees the
  states of that bond's basis, which the decimation kept for the k roots, so a partner the
  truncation discarded escapes it (the CAS(8,8) pair above is found with every state kept,
  `max_bond = 4096`, and not at 1024).
- Memory: the matvec executor takes up to `kcap` columns per apply and the Davidson keeps at
  least 3k vectors, see [chapter 15](theory/15-excited-states.qmd#sec-memory-k).

### The state dict

The engine hands an MPS to Python, and takes one back, as a dict. Every one carries `sym`
(`"u1"`), `norb`, `target` (the state's `(N, 2Sz)`; may be `None` for an isometry chain), `gauge`,
`order` (the orbital each site holds, `None` without reordering) and `layout`:

| key | `layout="blocks"` (what the engine hands out) | `layout="dense"` (`gpu_dmrg.state.Mps`'s) |
|---|---|---|
| `bonds` | per bond `0..norb`: `None` or its sector table `[(N, 2Sz, len), ...]` | per bond: `None` or the label `(N, 2Sz)` of every state |
| `sites` | per site: `None` or its isometry blocks `[(n, block, kept, array), ...]` | per site: `None` or `T[l, n, r]` |
| `centre` | the blocks `[(l, c1, c2, r, array), ...]` of `Ψ(l, c1, c2, r)`; `[]` for a chain | `None` or `Ψ[l, c1, c2, r]` |

Bond `b` sits between sites `b−1` and `b`. A bond is labelled by the orbitals its basis spans: those
to its left on the left of the centre, those to its right on its right. An isometry block maps the
sector `block` of the bond away from the centre and the site state `n` onto the sector `kept` of
the bond toward it, its array `|block| × |kept|`, so the labels add up, kept = block + site. A
centre block's array is `|l| × |r|`. The gauge says where things are: `"right"` — the centre over
sites 0, 1 (bond 0 the vacuum) and the environment isometries 2..norb−2, or as a chain 1..norb−2;
`"left"` — the system isometries 1..norb−3 and the centre over sites norb−2, norb−1 (bond norb the
vacuum), or as a chain 1..norb−2. The chain-edge sites are the identity onto the site basis: bond
norb−1 (right) or bond 1 (left) is that basis, the four states `(0,0) (1,1) (1,−1) (2,0)`.

## Module helpers

| function | meaning |
|---|---|
| `version()` | library version string |
| `overlap(a, b, gpu=None, tol=1e-10)` | `Dmrg.overlap` without a session, on the current device (`gpu=False` for the host). What `Mps.overlap` calls |
| `config_fields()` | the configuration keys: per field its `tuning` key, environment variable, type and default |
| `gpu_gemm_flops()` | the FP64 GEMM work (2mnk) the device matvec has executed so far this process |
| `gpu_vram_peak_mib()` / `gpu_pool_peak_mib()` | peak device memory observed so far this process (readable mid-run, e.g. from a SIGTERM handler) |
| `device_collective_transport()` | which transport the device collectives chose — `"nccl"`, `"cuda-aware-mpi"` or `"host-staged"`. Meaningful after a solve has run, at >1 rank |
| `nccl_skip_reason()` | why it is not NCCL — a shared card (naming the PCI bus id) vs `ncclCommInitRank failed`; `""` when NCCL is in use or was never attempted |
| `gpu_device_count()` | devices this process can see; 0 without one and in a build without the GPU backend |
| `gpu_pci_bus_id(ordinal)` | PCI bus id of visible device `ordinal` (`"0000:65:00.0"`), `""` when there is none. Selects no device. The identity of a card across processes: a launcher that masks each rank to its own card numbers every rank's card 0 |
| `local_gpu_device(comm=None)` | the device `gpu_device="auto"` takes on this rank (see the constructor table). Collective the first time for a communicator: the engine splits it by node |
| `fiedler_order(interaction)` | the order `reorder="fiedler"` and `"fiedler-mi"` use: the indices sorted by the Fiedler vector f (second-smallest eigenvector) of the Laplacian `diag(Σ_q I_pq) − I`, computed as `numpy.linalg.eigh(L)[1][:, 1]` is (same row sums, LAPACK `dsyevd` on the lower triangle). A reversed order is the same chain but not the same run, so the sign of f is fixed, not left to the LAPACK build: the chain runs along the input order, f is negated when `Σ_i (i − (n−1)/2)·f_i < 0`; when that sum is zero within roundoff (1e-10 relative to `Σ_i |i − (n−1)/2|·|f_i|`), the largest-magnitude component is made positive (the lowest index among those within 1e-10 of the largest). Equal components keep the lower index first |
| `exchange_interaction_matrix(h1e, g2e)` / `(h1e_a, h1e_b, g2e_aa, g2e_ab, g2e_bb)` | the matrix `reorder="fiedler"` orders by: K_pq = \|h_pq\|·1e-7 + \|(pq\|qp)\| from dense integrals; unrestricted ones reduced to `h_a + h_b` and `g_aa + 2 g_ab + g_bb`. The 1e-7 term only separates pairs whose exchange vanishes |
| `fit_noise_schedule(noise, n_sweeps, cut=True)` | the noise schedule a run of `n_sweeps` sweeps uses: amplitudes finite and ≥ 0, final sweep noise-free; a schedule of `n_sweeps` entries or more is cut to its first `n_sweeps − 1` (`cut=True`, what every run does) or refused with `ValueError` (`cut=False`, what `DMRGCI.kernel()` asks for) |

---

## Determinants from an `Mps`

`Mps.dets()` reads a stored state back out as its leading determinants; it forwards to
`gpu_dmrg.state.dets.dets_from_mps(tensors, bond_qs, ...)`. It runs in Python on the stored tensors,
not in the engine. [`python/README.md`](../python/README.md) has the details and
[MPS: determinants, isometries and states](examples/mps.qmd) the reasoning.

```python
occ, coeff = mps.dets(coeff_cutoff=1e-5)                    # host, numpy
occ, coeff = mps.dets(reference_set=occ)                    # these determinants, no search
occ, coeff = mps.dets(coeff_cutoff=1e-6, device="gpu")      # current CUDA device, through cupy
rows, coeff = mps.dets(coeff_cutoff=1e-7, device="gpu", packed=True, comm=comm, gather=False)
```

| parameter | default | meaning |
|---|---|---|
| `coeff_cutoff` | `1e-3` | keep every determinant with \|coeff\| above it. `0.0` keeps all; `None` finds a cutoff for `max_dets` |
| `max_dets` | `None` | at most this many, largest first |
| `pyscf_encoding` | `False` | `True` returns Python lists: one int per determinant, α bits `0..norb-1`, β bits `norb..2norb-1` |
| `max_frontier` | `None` | live prefixes the search may hold before it raises |
| `frontier_bytes` | `None` | bytes the search may hold before it raises; on the device, before it goes on in parts. `None`: 90% of the free memory, the device's on the device |
| `order` | the MPS's | site k holds orbital `order[k]`; the read-out comes back in orbital order, sign included |
| `reference_set` | `None` | evaluate these determinants instead of searching: rows as given, no cutoff, `max_dets` refused |
| `device` | `"cpu"` | `"gpu"` searches on the current CUDA device through cupy (`pip install -e 'python/[gpu]'`). Past `frontier_bytes` it goes on in parts instead of raising. `reference_set` is read there too |
| `packed` | `False` | `True` returns `(strings uint64 (ndet, 2), coeff)`, PySCF's `(alpha_str, beta_str)` with orbital k at bit k: 24 bytes a determinant. Up to 64 orbitals, not with `pyscf_encoding` |
| `comm` | `None` | an mpi4py communicator to share the search over. Collective: every rank makes the same call on the same MPS. One GPU per rank with `device="gpu"`. Not with `reference_set` |
| `gather` | `True` | with `comm`: `True` merges the shares on rank 0 and the other ranks return `None`; `False` leaves each rank its own share, sorted, `max_dets` counted over all ranks |

Returns `(occ, coeff)`: `occ` an `(ndet, norb)` uint8 array of 0/1/2/3 = empty/α/β/both, `coeff`
in PySCF's convention, largest \|coeff\| first (a reference set comes back in the order given).
The device and the ranks return the host's determinants, with coefficients to ~1e-16; rows of
equal \|coeff\| may come in another order.

---

## Engine gates (the `tuning` dict / `COMPOP_*` environment variables)

Every gate is a `tuning` key on the `Dmrg` constructor **and** the environment variable
`COMPOP_<KEY>` in capitals (read once at run entry; `prof_level_env` is `COMPOP_PROFILING`).
Precedence: environment < explicit kwargs < `tuning`. `_compop.config_fields()` lists every key
with its environment name, type and default. A `COMPOP_*` variable that names nothing the engine
reads stops the run before it starts; `DMRG_*` variables no longer configure the engine and are
named once in the log. Bool gates take a Python `bool` in `tuning` and `0`/`1` in the
environment. "Tristate" gates take −1 = adaptive/auto (default), 0 = force off, 1 = force on.
Budgets are in **doubles** (× 8 = bytes). Under MPI the configuration is broadcast from rank 0,
so all ranks always compute with identical gates.

Defaults are chosen so that **no gate needs touching for a correct, fast run** — the gates are
budgets for machines where the adaptive choices misjudge, levers that force a path the tests
compare, and diagnostics.

### Davidson eigensolver

| tuning key | env var | type (default) | function |
|---|---|---|---|
| `dav_maxdim` | `COMPOP_DAV_MAXDIM` | int (40) | Krylov subspace cap of the device Davidson. Also sizes the V/W VRAM reserve (2·maxdim·n doubles) subtracted from the U/V budget — smaller values free VRAM for larger GEMM chunks (16 is a good A/B). Floor 8. |
| `dav_rtol` | `COMPOP_DAV_RTOL` | float (1e-7) | residual-norm convergence threshold of every bond solve |
| `dav_rtol_warm` | `COMPOP_DAV_RTOL_WARM` | float (0 = off) | LOOSER threshold for the first `dav_warm_sweeps` sweeps (early sweeps refine the basis anyway — tight per-bond convergence there only buys matvecs) |
| `dav_warm_sweeps` | `COMPOP_DAV_WARM_SWEEPS` | int (0) | how many leading sweeps use `dav_rtol_warm` |
| `host_davidson` | `COMPOP_HOST_DAVIDSON` | bool (false) | kill switch: force the host Davidson loop (device matvec per iteration, subspace on CPU). Debug/fallback only — much slower. |

### Perturbative noise

| tuning key | env var | type (default) | function |
|---|---|---|---|
| `noise_jitter` | `COMPOP_NOISE_JITTER` | tristate (−1 = on) | which halves of a `noise` sweep perturb. −1/1 = both (default): density enrichment in the decimation **and** the guess jitter in the bond solve. 0 = kill switch for the jitter — density enrichment only, which is block2's noise model. The A/B isolation gate for the two halves (issue #15); inert on a sweep whose amplitude is 0, so it changes nothing without a `noise` schedule |

### Matvec plan / complementary-operator forming

| tuning key | env var | type (default) | function |
|---|---|---|---|
| `gpu_chunk_doubles` | `COMPOP_GPU_CHUNK_DOUBLES` | long (0 = adaptive) | U/V stage-buffer budget per buffer. Adaptive = free VRAM minus d_op/Ψ/σ/Davidson reserve, split in two. Set explicitly for deterministic multi-process budgeting. |
| `plan_batch` | `COMPOP_PLAN_BATCH` | int (0 = 32768) | terms per plan-build batch — bounds the host transient of the per-term descriptor build |
| `matvec_graph` | `COMPOP_MATVEC_GRAPH` | tristate (−1 = on) | the device matvec captures each GEMM stage of a chunk into a CUDA graph at the first apply of a bond (with several columns per apply: at the second apply of a column count) and launches the graph in that and every later apply: the same batched GEMMs in the same order, so the same bits, with one launch per stage instead of one host call per batched GEMM; 0 = direct calls |
| `form_resident` | `COMPOP_FORM_RESIDENT` | tristate (−1) | formed comp-ops (S/P/Q values built in d_op): −1 keeps them RESIDENT when they fit VRAM, else ROLLS through a window re-formed per chunk per apply. 1/0 forces the mode. |
| `form_chunk_doubles` | `COMPOP_FORM_CHUNK_DOUBLES` | long (0 = 128 Mi) | rolling forming-window budget |
| `form_persist_doubles` | `COMPOP_FORM_PERSIST_DOUBLES` | long (−1 = adaptive) | partial formed-residency budget in rolling mode (the most frequently accessed window blocks are formed once per bond instead of per chunk). 0 disables. |
| `no_compshell` | `COMPOP_NO_COMPSHELL` | bool (false) | kill switch: materialize the comp-ops on the host and upload them (the GPU never forms). A/B isolation of the device forming. |

### Device memory / chunk budgets

| tuning key | env var | type (default) | function |
|---|---|---|---|
| `gpu_managed` | `COMPOP_GPU_MANAGED` | tristate (−1) | d_op in CUDA managed (unified) memory as a LAST RESORT when the operators cannot fit VRAM as plain allocations. 1/0 forces. Managed paging is slow — treat a forced 1 as an experiment. |
| `grow_res_chunk_doubles` | `COMPOP_GROW_RES_CHUNK_DOUBLES` | long (0 = 256 Mi) | grow-projection result-pool cap (formed facs + intermediates per executor chunk). Raise on big cards for fewer/larger chunks. |
| `wastack_chunk_doubles` | `COMPOP_WASTACK_CHUNK_DOUBLES` | long (0 = 256 Mi) | per-group result-pool budget of the W·Astack P/Q forming |
| `formpq_resident` | `COMPOP_FORMPQ_RESIDENT` | tristate (−1) | on-demand-formed P/Q outputs stay device-resident (referenced by the matvec) when they fit; 0 forces the host path |
| `comps_slab_doubles` | `COMPOP_COMPS_SLAB_DOUBLES` | long (0) | slab size of the matvec comp-S region, the unit of its completion collective; 0 = the forming budget (`wastack_chunk_doubles`) |
| `comps_residual_budget_doubles` | `COMPOP_COMPS_RESIDUAL_BUDGET_DOUBLES` | long (0) | sources without a device copy that the comp-S forming makes resident per call; 0 = 2 GB resident and a quarter of the free device memory per piece |
| `stack_budget_doubles` | `COMPOP_STACK_BUDGET_DOUBLES` | long (128 Mi) | scratch of the comp-S stack-GEMM former (weights, gather piece, GEMM output) |
| `form_cache_bytes` | `COMPOP_FORM_CACHE_BYTES` | long (−1 = auto) | pinned-host cache of the comp-op set formed inside every apply (rolling residency): the first apply keeps a copy, the later ones copy it back; 0 = off, N = byte budget |
| `dav_reserve_dim` | `COMPOP_DAV_RESERVE_DIM` | int (−1 = auto) | Krylov vectors the plan reserves device memory for; auto = the runtime's minimum (8) |
| `rdm_batch_mb` | `COMPOP_RDM_BATCH_MB` | long (0 = auto) | device budget per batch of the grouped RDM evaluation; auto = a quarter of the free memory, at most 1 GB |
| `ab_stash_doubles` | `COMPOP_AB_STASH_DOUBLES` | long (−1 = auto) | cross-bond device-resident A/B stash budget (the grow's outputs stay on the GPU for the next bond's forming/projection). Auto = 1 Gi doubles, EXCEPT under the active A/B host-offload where only the free-VRAM-aware cap applies (the stash gates the spill there). A sweep's grow keeps the stash only where its forecast device peak with it (the incoming stash, the cre/des region, the grow's pool and context included) stays within the device. 0 disables the stash (and with it the offload's saving). |

### A/B offload and device residency

| tuning key | env var | type (default) | function |
|---|---|---|---|
| `ab_offload` | `COMPOP_AB_OFFLOAD` | tristate (−1 = auto-ON) | A/B host-offload: the grow spills the renormalized A/B per-op to the OOC scratch; the grown side lives as diagonal stubs backed by the device stash and never re-enters host RAM (the dominant per-rank RAM saving at high bond dimension), the other half hydrates per bond. Exact and bit-identical; when the stash does not fit the device the grown A/B come back to the host, and when the grow's host forecast passes the host room they go to the spill file operator by operator as the projection completes them (the block keeps stubs). Auto = ON whenever `gpu` + `ooc`, in either symmetry; 0 = kill switch |
| `ab_prefetch_bytes` | `COMPOP_AB_PREFETCH_BYTES` | long (−1 = auto) | under the A/B offload, the next bond's A/B spill is read into host memory in the background while the bond before it runs, and the hydration takes it from there. Auto = one block's spill (the rank's share), at most half the host memory the rank has left; N = at most N bytes, the rest is read at the hydration; 0 = read at the hydration. Same bytes, so the results do not change |
| `cd_device` | `COMPOP_CD_DEVICE` | tristate (−1 = auto) | at more than one rank, hydrate the distributed cre/des of the solve window into a device region instead of the host stores; 0 = host windows |
| `cd_release` | `COMPOP_CD_RELEASE` | tristate (−1 = auto) | hand the cre/des region to the Davidson: the matvec copies the few operands it reads from it and frees it; auto = when the region is at least 1/8 of the device |
| `cd_stream` | `COMPOP_CD_STREAM` | tristate (−1 = auto) | never hold the cre/des region whole: a resident forming reads it once, slice by slice, and the grow keeps only the cre its pairs need; auto = when the region is at least 1/8 of the device |
| `cd_stream_slice` | `COMPOP_CD_STREAM_SLICE` | long (256 Mi) | doubles per streamed cre/des slice |
| `stash_park` | `COMPOP_STASH_PARK` | int (1) | park the grow source's device stash in pinned host memory while the Davidson runs, when the matvec reads nothing from it; 0 = keep it |
| `ab_release` | `COMPOP_AB_RELEASE` | int (1) | free the A/B region before the Davidson when the matvec reads nothing from it; 0 = keep it |
| `meas_ab_device` | `COMPOP_MEAS_AB_DEVICE` | tristate (−1 = on) | under the A/B offload, the measurement sweep reads the environment block's pairs from the A/B device window and the system block's B_ii from the grow stash, as the solve sweep does, instead of hydrating both blocks on the host per bond. A block that neither holds is hydrated on the host as before. Same values, so the RDMs and ⟨S²⟩ do not change. In `sym="su2"` the measurement reads both blocks uncoupled on the host and hydrates the stubbed ones there. 0 = host hydration |

### Memory plan

| tuning key | env var | type (default) | function |
|---|---|---|---|
| `plan_strict` | `COMPOP_PLAN_STRICT` | int (0) | 1 = a bond that fits in no memory mode in the forecast of the next sweep stops the run before that sweep; 0 = a `[mem-plan] warning` line, the run goes on and each bond's plan steps down at run time. The forecast runs after every sweep once a sweep has grown the side the next one grows, on the block shapes the sweeps left (none before the first sweep; in `sym="su2"` the shapes count multiplets and the reduced blocks the triangle rule allows), and prints `[mem-plan]` header and summary lines, with `profiling ≥ 2` one line per bond, below that only the bonds that fit in no memory mode |
| `plan_safety` | `COMPOP_PLAN_SAFETY` | float (1.0) | factor on every predicted figure of the forecasts |
| `plan_policy` | `COMPOP_PLAN_POLICY` | int (1) | the device memory the decisions are made against: 1 = the run's capacity (the free device memory at the run's start, the smallest over the ranks) and the bond forecast's sets resident through the solve as the reserve next to the matvec; 0 = the free device memory each component measures at its first call and the ledger of resident buffers. Each bond's v0 decisions are checked against the v1 ones and a difference is printed as `[plan-shadow]` |

### MPI transport

| tuning key | env var | type (default) | function |
|---|---|---|---|
| `device_mpi` | `COMPOP_DEVICE_MPI` | tristate (−1 = auto) | pass device pointers into the MPI collectives / bootstrap NCCL. 0 = kill switch: host-staged transport everywhere (also skips NCCL). |
| `s_device_reduce` | `COMPOP_S_DEVICE_REDUCE` | bool (false) | force the matvec-S device-region reduce without a device transport (host-staged allreduce) — test/CI knob; normally auto when NCCL or CUDA-aware MPI is up |
| `s_inflight` | `COMPOP_S_INFLIGHT` | int (2) | comp-S slab completions kept in flight while the next slab forms (2 = ping-pong) |
| `owner_s_weight` | `COMPOP_OWNER_S_WEIGHT` | float (1.5) | matvec cost of one S key in units of an opposite-spin pair term; the balanced map gives the ranks that hold more S keys fewer pairs in the blocks up to the middle of the chain. 0 = S keys not counted. |
| `s_split` | `COMPOP_S_SPLIT` | int (-1) | split the matvec comp-S keys of a bond into parts (ranges of the row sectors of their operators) placed by cost: every rank's other matvec work plus the parts placed so far, largest part first on the least loaded rank. 0 = never (S keys whole, round robin by spin-orbital), 1 = when the ranks outnumber the S keys of the bond (two per orbital in U(1), one in SU(2)), 2 = at every rank count above one, -1 = 2 in SU(2) (its S couplings carry a large share of the matvec, so their parts even out the uneven pair work of a bond) and 1 in U(1) |
| `s_split_parts` | `COMPOP_S_SPLIT_PARTS` | int (0) | with the split on, cut every comp-S key into at least this many parts where its rows and the rank count allow (a test lever); 0 = parts by cost alone |
| `dist2d` | `COMPOP_DIST2D` | int (0) | the distribution of a run over its ranks: 0 = 1D, one map over all ranks; 1 = 2D, the ranks as a grid of P_r rows × P_c columns, rank r in row r / P_c and column r % P_c, each row inside one host (or made of whole hosts when P_c exceeds the ranks per host). The rows and the columns get their own MPI communicators and, when the run's device collectives are on NCCL, device communicators split from the run's one, which then shares its resources with them. The owner maps are the 1D ones. The device P/Q forming runs by columns: the sector cut of each forming group gives every column a range of the outputs' rows (cut inside a sector larger than a column's share), the row exchanges the slices of its ranks' sources slab by slab, each column forms its rows of every output, completes them by a reduce-scatter onto the rows of the outputs' owners, and every owner gathers its outputs from its row. With `dist2d_comps` = 1 the device comp-S forming of the matvec runs by columns the same way: one sector cut of the S keys' rows per half, the row exchange of the row slices of the sources, each column forming its rows of every key, a reduce-scatter onto the rows of the keys' consumers (the S-key owners, or the ranks of the parts of the S split, which keep their 1D placement over all ranks) and the row gather, in place of the directed completion it keeps by default. The results agree with 1D to roundoff. The other completions are still the 1D ones; with P_c = 1 the run is bit-identical to 1D. The memory report books the column paths' buffers as `col-region` (the column slabs and pieces) and `src-slices` (the exchanged source slices and the weights). A run that cannot have the grid stops on every rank with the reason: np not a multiple of P_c, a row across hosts that also hold other rows, an axis communicator that does not come up, or `sym="su2"` (1D only). The `[compop] 2D distribution:` line names the grid and the transport of its axes. 2 = the 2D grid with the matvec by cells: the pairs go to the grid rows by the balanced map over the rows and to a storage rank inside the row; the P/Q forming leaves every rank of a pair's row its column's rows of the outputs (no row gather), every rank of the row computes the pair's terms with those rows, and the normal side's A/B of the row's pairs are broadcast on the row each bond. The rows go to the columns by the cut of `dist2d_ranges`, the pieces costliest first, each onto the column of the least work so far, weighed by the matvec work their terms counted at the bond's last visit (an estimate from the two-site state's blocks at the first visit): a GEMM's flops, 64 for every element it reads or writes and for every element of its output the reduction reads, and 4·10⁶ for the GEMM itself, so that small GEMMs weigh by their traffic and their count. A bond whose cut takes row ranges inside sectors runs one Davidson column per matvec apply. A bond whose resident P/Q forming or whose row's A/B replicas do not fit the device runs as value 1 and prints `[compop] bond <b>: the resident P/Q or the row replicas do not fit, option A (no cells)`. The results agree with 1D to roundoff |
| `dist2d_cols` | `COMPOP_DIST2D_COLS` | int (0) | the columns P_c of the 2D grid; 0 = the ranks per host (every host must then hold the same number) |
| `dist2d_comps` | `COMPOP_DIST2D_COMPS` | int (0) | the completion of the device comp-S forming on a 2D grid of several columns: 0 = the directed completion of 1D (each slab reduced onto the host of its keys' consumers, then shared on that host), 1 = by columns (see `dist2d`) |
| `dist2d_ranges` | `COMPOP_DIST2D_RANGES` | int (1) | the cut of the matvec by cells (`dist2d` = 2) over the columns: 0 = whole sectors; 1 = a sector costlier than a column's share in row ranges of that cost and a rest, and, when the heaviest column still passes the share by more than 2 %, the pieces placed again costliest first onto the column with the most room under the share, a piece larger than that room cut to fill it; 2 = every sector of at least P_c rows in P_c row ranges. Other values stop the run |
| `pq_scatter` | `COMPOP_PQ_SCATTER` | int (1) | the completion of the 1D device P/Q forming above one rank: 1 = the column path of the 2D grid at one column: every slab is laid out by owner, reduce-scattered in equal chunks, and each rank sends the parts of its chunk to the owners they belong to (about half the wire volume of the all-reduce at any rank count); 0 = an all-reduce of every slab, after which each rank keeps its outputs. The results agree to roundoff, and each is bitwise reproducible run to run. A 2D grid of several columns always completes by columns, its column slabs in the same equal chunks |

### Decimation

| tuning key | env var | type (default) | function |
|---|---|---|---|
| `gpu_dense` | `COMPOP_GPU_DENSE` | int (−1 = auto) | the decimation's ρ build and the White prediction as device GEMM batches; auto = from a minimum GEMM work up; 1 = always, 2 = always with a host self-check, 0 = host only. A run with `gpu=False`, or a process without a device, takes the host path in every mode |
| `gpu_eigh` | `COMPOP_GPU_EIGH` | tristate (−1 = auto) | the decimation's eigensolves on the device; auto = sectors of dimension ≥ `gpu_eigh_dim`, solved one after the other on the device while the host solves the smaller ones; 1 = from dimension 64 up, 0 = host only |
| `gpu_eigh_dim` | `COMPOP_GPU_EIGH_DIM` | int (256) | the smallest sector dimension `gpu_eigh` auto solves on the device |

### Diagnostics

| tuning key | env var | type (default) | function |
|---|---|---|---|
| `debug` | `COMPOP_DEBUG` | bool (false) | warm-up sector-coverage lines + per-bond `[PLAN]` host-memory dumps |
| `prof_level_env` | `COMPOP_PROFILING` | int (0) | raise the profiling level of a run launched without the `profiling` kwarg |
| `rdm_verify` | `COMPOP_RDM_VERIFY` | bool (false) | evaluate every RDM element a second time through the per-element reference and report the largest deviation per bond (slow) |
| `nan_check` | `COMPOP_NAN_CHECK` | int (0) | after every device matvec, test σ for non-finite values and, on the first hit, report which operand or GEMM holds them and stop |
| `poison_foreign` | `COMPOP_POISON_FOREIGN` | int (0) | at more than one rank, overwrite foreign-owned store values with NaN after every grow (the distribution audit); bit mask 1 = cre/des, 2 = S |
| `cost_dump` | `COMPOP_COST_DUMP` | int (0) | after every bond, append the matvec GEMM work of each of the rank's term keys and its measured seconds to `cost_r<rank>.tsv` in the working directory |
| `gemm_dump` | `COMPOP_GEMM_DUMP` | int (0) | the sweep, counted from 1, whose device matvec executors write their GEMM lists (plan entries, batched runs, lanes, reductions, operand routes) to `gemm_s<sweep>_<dir><bond>_r<rank>_<n>.gdump` in the working directory (dir `f` or `b`); with profiling the run's measured GEMM seconds are appended when the executor ends. `compop_gemm_replay` replays a file on one GPU |
| `comm_skew` | `COMPOP_COMM_SKEW` | int (0) | a barrier before each blocking collective, so the collective ledger books the wait for the latest rank as skew |
| `net_probe` | `COMPOP_NET_PROBE` | bool (false) | measure the collective throughput before the first sweep and print an `[net]` report |
| `crash_trace` | `COMPOP_CRASH_TRACE` | tristate (−1 = on) | on a fatal signal report rank, phase and call stack; 0 = the launcher's report |

### Environment variables that are not gates

| env var | function |
|---|---|
| `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` | thread counts; the engine pins BLAS to 1 thread during sweeps (its own OpenMP parallelism) unless `OPENBLAS_NUM_THREADS` is set explicitly |
| `COMPOP_SCRATCH` | OOC scratch root (the `scratch_dir` kwarg supersedes it) |
| `COMPOP_SYM` / `COMPOP_GPU` / `COMPOP_OOC` / `COMPOP_GPU_DEVICE` / `COMPOP_WARMUP_BOND` / `COMPOP_E_CONV` | env defaults of the `sym` / `gpu` / `ooc` / `gpu_device` / `warmup_bond` / `e_conv` kwargs (`COMPOP_GPU_DEVICE=auto` for the engine's choice) |
| `COMPOP_RSS_TRACE` / `COMPOP_RSS_ALARM_MB` / `COMPOP_RSS_LIMIT_MB` / `COMPOP_RSS_SAMPLE_MS` | the host-memory sampler: trace lines, an alarm threshold, a hard limit that stops the run, the sampling period |
| `COMPOP_MALLOC_MMAP_KB` / `COMPOP_MALLOC_ARENAS` | glibc allocator settings applied at run entry |
| `COMPOP_SU2_VERBOSE` | per-bond lines of the spin-adapted sweep |
| `COMPOP_MODULEPATH` | where the Python package looks for `_compop` |
| `COMPOP_COLL_TRACE` | a directory: every collective call appends its function name and byte count to `coll.<rank>.txt` there, in call order — two runs whose files differ issued different collective sequences |
| `COMPOP_PLAN_HASH` | any value but `0`: every compiled matvec plan prints one `[planhash]` line to stderr (rank, symmetry, sequence number, entry counts and a hash of the plan's entries, chunks, operand sizes and identities without their generation, and forming) — two runs with the same lines compiled the same plans |
| `COMPOP_GEMM_DUMP_BONDS` / `COMPOP_GEMM_DUMP_RANKS` | comma-separated bonds and ranks whose executors `gemm_dump` writes (default every bond, rank 0) |
| `COMPOP_MEM_DEVICE_BYTES` / `COMPOP_MEM_HOST_BYTES` / `COMPOP_MEM_DISK_BYTES` | shrink the memory a run may use per rank to at most the given bytes: the device, the host share and the scratch share. The host is the memory of the NUMA nodes that have CPUs (memory-only nodes such as a coherent GPU's memory do not count; MemTotal without NUMA information, `hw.memsize` on macOS), at most the cgroup limit; a rank bound to some NUMA nodes shares their memory with the ranks bound to them, an unbound rank the host's with the ranks on the host. The scratch share is the free space of the scratch file system divided among all ranks of the run when it is a network or parallel file system, else among the ranks of the host. Measured once per run before the warm-up and reduced over the ranks; `profiling ≥ 1` prints them as `[mem-capacity]`, with a warning when the host memory free at the start is less than half of the share. The forecasts read them |
| `COMPOP_MEM_REPORT` | a file: every bond writes one JSON object per line for each phase, space and tag it predicted or measured, `{"run", "sweep", "dir", "bond", "phase", "space", "tag", "predicted", "measured", "kind"}` in bytes (`null` where a side has no figure; `kind` with a predicted figure: `exact`, `bound` or `cap` for a tag, `none` for a tag predicted in other phases only, `total` for a phase's sum). The predicted side is the bond's memory forecast, the measured side the device ledger's phase peaks (spaces `device`, `pinned`, `managed`) and the sampled resident host memory of the phase (space `host`, tag `rss`); after every half sweep the rank's scratch files by kind (space `disk`, bond −1); per run the capacities (phase `run`). Rank 0 writes the named file, rank r the same name with `.r` appended (`report.json.1` for rank 1) |
