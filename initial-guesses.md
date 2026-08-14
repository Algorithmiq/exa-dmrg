# MPS starting-point strategies (PR #12 / issue #5)

## Context

Issue #5 established that a noiseless two-site sweep settles on non-global fixed points, and that
**the warm-up seed is the dominant variable** — a spread up to 79 mHa at fixed bond dimension, same
code, same integrals. It also established there is no safe seed *rule*: the clean seed sets for
N2/STO-3G and OH/6-31G are disjoint, and N2/cc-pVDZ CAS(10,10) at M=64 traps at every seed tried.

#5's decision comment picks the perturbative noise term as the escape mechanism, and Fabian is
taking that in parallel. This PR takes the **starting-point** track: two of the four proposals from
#5 — Fiedler/MI orbital reordering and the SCI→MPS initial guess of
[Li 2021, Electron. Struct. 3 014001](https://iopscience.iop.org/article/10.1088/2516-1075/abe192)
(the PDF added in `734991a`).

Framing that decides the gates: **a better starting point moves which basin you start in; it does
not give the sweep a mechanism to leave one.** Reordering is the partial exception — it changes the
ansatz's locality structure, which is why #5 ranked it "targets the mechanism directly". So:
convergence-rate gates are required; trap escape is measured and reported, not required.

## Prerequisite: rebase onto `feat/pyscf_interface`

`feat/initial_guesses` is cut from `main` and has **no Python layer** — no `DMRGCI`, no
`convergence_ladder.py`, no `test_truncated_convergence.py`. All of it is on `feat/pyscf_interface`
(PR #2, 82 commits ahead of the shared merge-base `6bbe53e`). None of the work below is possible on
the current base, and #5's numbers cannot even be reproduced there.

```
git rebase --onto feat/pyscf_interface main feat/initial_guesses
gh pr edit 12 --base feat/pyscf_interface
```

PR #12 then stacks on PR #2. Every path below is relative to the rebased tree.

## Two things to get right before anything else

**Pin `OMP_NUM_THREADS=1` for every comparison against #5's tables.** `mc.get_h1eff()` is not
byte-reproducible under threaded BLAS (issue #6) — 19/20 repeats differ at 4 threads, 0/20 at 1.
That last-bit variation flips which basin a trapping cell lands in, so a `--baseline` diff carries
integral noise large enough to move a rung by 7e-02. It reads as a result when it is noise.
`tests/python/test_truncated_convergence.py:54-81` already builds its Hamiltonians under
`lib.with_omp_threads(1)` for exactly this reason — follow that pattern in anything new.

**Land the export → seed round-trip gate (§2) before writing any conversion code (§3).** A sign or
sector-ordering error in the SCI→MPS step still produces a valid, normalized, correctly-shaped MPS.
Nothing structural catches it — only an energy check does. Debugging that on top of an unproven
`BlockC` convention means chasing two unknowns at once; with the round-trip already green, a
failure is unambiguously in the conversion.

---

## 1. Fiedler / MI orbital reordering — Python only, no C++

The engine has no ordering concept: **the chain order *is* the integral index order**
(`docs/theory/04-molecules.qmd:28`). There is no site-order vector in `FCIDUMP`, `QopsConfig` (which
must stay trivially copyable for the MPI byte-broadcast) or `SessionState`. So a permutation can only
be applied to `h1e`/`g2e` before `q.Dmrg(...)` is constructed.

**Reuse, do not rewrite** — `examples/python/orbital_analysis.py:82-110` already has the three
functions, validated by hand: `fiedler_order(mi)` (2nd eigenvector of the MI graph Laplacian),
`reorder(h1e, eri, order)` (`numpy.ix_` on the dense `norb**4` ERI), `cost(mi)` (`Σ I_pq·|p−q|`).
Promote them into `python/gpu_dmrg_scf.py` and have the example import them.

Wire into `DMRGCI`:

- New attributes `reorder='off' | 'fiedler'` and `reorder_bond=None` (probe M; default
  `max(16, max_bond // 8)`), assigned **before the `self._keys = set(...)` freeze at line 658** or
  `check_sanity` warns.
- In `_solve` (around `python/gpu_dmrg_scf.py:817-823`), between `_normalize_integrals` and the
  `q.Dmrg(...)` construction: run a cheap probe solve at `reorder_bond` → `mutual_information()` →
  `fiedler_order` → `reorder` → construct the real session on the permuted integrals. Store the
  permutation on the solver.
- **Inverse-permute every output.** This is the correctness-critical half: `make_rdm1s`,
  `make_rdm12s`, `orbital_entropy`, `spin_orbital_entropy`, `mutual_information` all currently
  forward straight to the session (`:935-1035`). A CASSCF orbital gradient built from RDMs in the
  wrong orbital order is silently wrong — worse than the trap this PR is about. Spatial results
  invert with `numpy.ix_(inv, inv)`; spin-orbital results are indexed `i*2+s` (s=0 α), so the
  permutation lifts as `2*inv[i]+s`.
- Unrestricted path: permute all of `(h1e_a, h1e_b)` and `(eri_aa, eri_ab, eri_bb)` identically.

Cost note for CASSCF: reordering invalidates MPS reuse and interacts with DIIS history
(`orbital-optimization.md:313`), so the probe must not run every macroiteration —
`approx_kernel` should reuse the permutation from the last full `kernel`.

## 2. MPS export / seed — the C++ work, shared with issue #10

Nothing today accepts an externally-prepared state. `compute()`'s only seed knob is the integer
`warmup_bond`; `project()` resumes only from the in-process retained MPS; `DMRGCI.kernel(..., ci0=)`
accepts `ci0` and **documents that it is ignored** (`python/gpu_dmrg_scf.py:737`).

**The insertion point is smaller than "portable MPS save/load".** The warm-up loop at
`src/qops/dmrg_qops.cpp:1057-1129` already walks right-to-left building the environment chain:

```cpp
const DenseMatrix Cd = lowest_h_eigvecs(Hd, warmup_cap, Hs.qn, n_target);      // :1096
CenvBc[k] = blockc_from_dense(Cd, Hs.qn, Xr.dim(), /*sysSide=*/false);         // :1097
Rblk[k]   = grow_renorm_left_bs(Xr, k, ints, complement(k, K-1), CenvBc[k]);   // :1099
```

Seeding = **replacing the source of `CenvBc[k]`** with the supplied MPS's tensor at site `k`. The
`grow_renorm_left_bs` recursion then rebuilds the H-dependent `Rblk` unchanged. Two consequences
that make this tractable:

- Only the **right-canonical** environment chain is needed. The left chain is re-seeded fresh
  (`Lblk[0] = init_renorm_block(0, ...)`, `:1118`) and `CsysBc` is built during sweep 0. Li's
  algorithm produces right-canonical tensors by construction (their eq. 11), so this matches.
- Because `Rblk` is rebuilt from the integrals every time, the same path serves **issue #10**: after
  a CASSCF macroiteration the orbitals have rotated and the Hamiltonian changed, so the operator
  blocks *have* to be rebuilt — only the isometries carry over.

Deliverables:

- `QopsSession::export_mps()` / `seed_mps(...)` in `include/qops/session.hpp` +
  `src/qops/session.cpp`, bound in `src/qops/bindings_qops.cpp` (nanobind, `NB_MODULE(_dmrg_qops)`
  at `:147`). Exchange format: per-site dense blocks + `(N, 2Sz)` sector metadata as numpy arrays —
  **not** the `serialize.hpp` binary format, whose header states it is a same-host,
  non-endian-portable scratch cache (`include/qops/serialize.hpp:17`).
- Optionally also carry the centre wavefunction into `guessFbv[0]`, so sweep 0 bond 0 starts from
  the supplied state rather than the Davidson cold-start spike
  (`src/qops/dmrg_qops.cpp:141-163`, `src/qops/cuda_davidson.cu:172-189`).
- `BlockC` structural matching (`include/qops/renorm_bs.hpp:18-27`) is the real risk: the supplied
  isometry's row space must agree with the engine's environment basis ordering. Gate it with the
  round-trip below before any SCI code is written.

## 3. SCI → MPS conversion — Python, on top of §2

The conversion itself stays in Python: the CI vector is small, and numpy is far cheaper to debug
than block-sparse C++.

- **Source: Dice/Arrow via `pyscf.cornell_shci`.** New external binary dependency — there are zero
  hits for `cornell_shci`/`shci`/`Dice` anywhere in this repo's history, and `python/pyproject.toml`
  currently pins only `numpy, pyscf>=2.5`. Needs a `requires_shci` skip predicate alongside
  `requires_engine` (`tests/python/_common.py:45`), plus a note in `python/README.md` on obtaining
  the binary. Tests must skip cleanly without it.
- **Algorithm (Li 2021 §2.2, eqs 5–11).** Per bond, bipartition the determinant set, SVD the CI
  coefficient matrix `Ψ_lr = UΣV†`, keep the right renormalized states `{|v_α⟩}` (right-canonical
  form), then form `T[k]_{n_k,l,r} = ⟨n_k v_r | v_l⟩`. Truncate to `max_bond`.
- **Do the SVD per `(N, 2Sz)` sector**, so the result is block-diagonal in the quantum numbers and
  maps directly onto `BlockC` — a dense SVD followed by sector-sorting will not reproduce the
  engine's block structure.
- **The sign convention is where this breaks silently.** Li's eq. 13 gives the factor relating
  grouped (all α then all β) to interleaved spin-orbital ordering. The engine uses spatial-orbital
  sites of local dimension 4 (`|0⟩,|↑⟩,|↓⟩,|↑↓⟩`) with spin-orbital index `i*2+s`, `s=0` α — the
  same interleaving already documented in `python/unrestricted_FCIDUMP.py:17-26`. Dice returns
  `(alpha_string, beta_string)` bit patterns; the mapping needs the fermionic reordering sign made
  explicit and tested against small exact cases.
- If §1 is active, the determinants must be permuted into the same orbital order, with signs.
- Entry point: honour `ci0` in `DMRGCI.kernel` (`:730-741`) instead of discarding it, and drop the
  "there is no MPS restart" line from the docstring and `python/README.md`.

---

## Verification

**Bit-identity first.** Reordering off and no seed supplied ⇒ byte-identical energies and exact-zero
RDM differences against today, on every existing gate. This is the check that makes the change safe
to land; it follows the two-tier policy in `tests/python/test_engine_gates.py:8-22`.

**Round-trip (gates §2 on its own, no SCI needed):** converge a run, `export_mps()`, construct a
fresh session on the same Hamiltonian, `seed_mps()`, sweep → same energy to ~1e-12. This is what
proves the `BlockC` convention matches, and it should land and pass before any conversion code is
written.

**Conversion fidelity (gates §3):** on a cell where CASCI is computable, convert the *exact* CI
vector at full bond dimension and assert the seeded run reproduces CASCI in ~1 sweep. A conversion
with a sign error still produces a valid normalized MPS — only an energy check catches it.

**Convergence rate — the actual acceptance criterion for this PR.** `examples/qops/convergence_ladder.py`
is the harness; strategies are pluggable at `STRATEGIES` (`:286`), "a new one is ~10 lines". Add
`reorder` and `sci` alongside `cold`/`warm`/`ramp`, then diff per rung:

```
python examples/qops/convergence_ladder.py --system n2-ccpvdz-stretch --strategies cold --json cold.json
python examples/qops/convergence_ladder.py --system n2-ccpvdz-stretch --strategies reorder --baseline cold.json
```

Read `sweeps` and the E(M) shape, not just the final energy. Pin `OMP_NUM_THREADS=1` — `get_h1eff()`
is not byte-reproducible threaded (issue #6), and `--baseline` diffs otherwise carry integral noise
large enough to move a trapping cell by 7e-02.

**New tests** go in `tests/python/` — the `pyscf_dmrgci` CTest globs the whole directory, so a new
`test_orbital_reordering.py` / `test_sci_guess.py` needs no CMake edit. Conventions: `unittest`,
`@requires_engine` as a class decorator, no pytest markers or fixtures. For asserting a new knob
reaches the engine without a GPU, copy the `StubDmrg` recorder in
`tests/python/test_approx_schedule.py:52-77`.

**Two deliberate tripwires will fire if a strategy escapes a trap** — both carry instructions in
their own docstrings, and neither should be edited casually:

- `tests/python/test_truncated_convergence.py:470` `KnownTrap.test_the_ladder_is_monotone` is
  `@unittest.expectedFailure`; an escape turns it into an unexpected success, i.e. a suite failure.
  Confirm the escape is general before deleting the decorator, per its docstring.
- `tests/python/test_convergence_analysis.py` `TheDocumentedBlindSpot` asserts `rep['failed'] == []`
  on OH/6-31G CAS(6,7) at M=32; it is written so the change shows up here.

## Order of work

§1 is pure Python with an existing prototype and can land on its own. §2 is the C++ prerequisite for
§3 and is independently valuable (closes issue #10). §3 lands last, behind the round-trip gate.

## Deliberately not doing

- **Bond-dimension ramping / `project()` as a starting point.** Measured and ruled out in #5: it
  inherits the first rung's basin verbatim and can be worse than a cold start at the same target M.
- **Changing the `warmup_bond` default.** #5 records an implemented-and-reverted attempt
  (`min(max_bond, max(16, max_bond // 8))`) that fixed both stretched-N2 cells and broke the OH
  doublet gate by 2.6e-03.
- **The perturbative noise term** — Fabian's track, in parallel.
