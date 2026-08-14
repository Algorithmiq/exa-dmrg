# Own orbital optimization for DMRG-SCF — what it takes, and what the GPU can actually do

Companion to [plan.md](plan.md). That document wraps `_dmrg_qops` as a PySCF fcisolver and lets
`mcscf.CASSCF` drive the orbitals. This one is about **replacing that driver with our own**: what has
to be built, in what order, and — the question that actually decides the design — **which parts are
worth putting on the GPU and which must stay on the CPU**.

The short version of the GPU answer, up front, because it should shape effort allocation:

> For the active spaces this engine targets (CAS(30,30) and up at M ≳ 1000), the orbital optimizer is
> **a few percent of the runtime**. The DMRG solve dominates by one to three orders of magnitude.
> GPU-porting the orbital math is therefore *not* where the wins are. The wins are (1) needing fewer
> DMRG calls, and (2) making each DMRG call cheaper by seeding it from the previous MPS.
> Section 5 quantifies this; section 8 says when the conclusion flips.

---

## 1. Why write our own at all

Reasons that justify the work:

- **PySCF's one-step CASSCF cannot use a DMRG solver properly.** `mc1step.solve_approx_ci` needs
  `contract_2e` on a dense CI vector to build the CI response ([plan.md](plan.md) §2.2). An MPS
  cannot supply it, so `approx_kernel` short-circuits the coupling and DMRG-CASSCF degenerates to a
  two-step method regardless. We are not giving up a capability we had.
- **Active-active rotations are not redundant for DMRG** (§6.1). PySCF treats them as an add-on
  (`internal_rotation`); for us they are a first-class part of the parametrization.
- **Orbital *ordering* is a genuine optimization variable for DMRG** and has no CASSCF analogue
  (§6.3). The engine already exposes the quantities that drive it — `mutual_information()`,
  `orbital_entropy()` — and nothing in PySCF will ever call them.
- **Macroiteration cost control.** With our own loop we decide the DMRG accuracy per macroiteration
  (bond dimension ladder, sweep count, convergence threshold) as a function of the orbital gradient
  norm. That scheduling is where the real speedup lives, and PySCF gives us no hook for it.

Reason *not* to: everything below is well-trodden and PySCF already does it correctly. Build it
because of the four bullets above, not for its own sake — and keep PySCF's CASSCF as the reference
oracle for as long as possible (§7).

---

## 2. The math that has to be implemented

Notation: spatial orbitals; `i,j` inactive (doubly occupied core), `t,u,v,w` active, `a,b` virtual,
`p,q,r,s` general. `N = nmo ≈ nao`, `n_c/n_a/n_v` the three subspace sizes. Spin-traced RDMs in the
convention [plan.md](plan.md) already fixes (the one PySCF's `make_rdm12` uses):

```
E = Σ_pq h_pq γ_pq + ½ Σ_pqrs (pq|rs) Γ_pqrs + E_nuc
```

### 2.1 Energy with the core folded in

```
E_core   = 2 Σ_i h_ii + Σ_ij [ 2(ii|jj) − (ij|ji) ] + E_nuc
h^eff_tu = h_tu + Σ_i [ 2(tu|ii) − (ti|iu) ]
E        = E_core + Σ_tu h^eff_tu γ_tu + ½ Σ_tuvw (tu|vw) Γ_tuvw
```

`h^eff` and `E_core` are exactly what `mc.get_h1eff()` returns and what the DMRG session is
constructed with. Nothing new here — it is the interface we already have.

### 2.2 Parametrization and the non-redundant blocks

Rotate `C(κ) = C₀ exp(κ)` with `κ = −κᵀ`. Which blocks are free:

| block | CASSCF | **DMRG at finite M** |
|---|---|---|
| inactive–virtual `(i,a)` | free | free |
| inactive–active `(i,t)` | free | free |
| active–virtual `(t,a)` | free | free |
| **active–active `(t,u)`** | **redundant** | **free — the energy depends on it** |
| inactive–inactive, virtual–virtual | redundant | redundant |

```
n_rot = n_c·n_a + n_c·n_v + n_a·n_v   [ + n_a(n_a−1)/2  for DMRG ]
```

For CAS(30,30) in a 200-orbital basis with `n_c = 21`: `n_rot ≈ 21·30 + 21·149 + 30·149 = 8229`,
plus 435 active-active. **A few thousand parameters** — this is a small optimization problem. Keep
that number in mind for every "should this be on the GPU" question below.

### 2.3 Gradient via the generalized Fock matrix

Two intermediates:

```
F^I_pq = h_pq + Σ_i [ 2(pq|ii) − (pi|iq) ]                  # inactive (core) Fock
F^A_pq = Σ_tu γ_tu [ (pq|tu) − ½ (pt|uq) ]                  # active Fock
```

The generalized Fock has one formula per row block:

```
F_iq = 2 ( F^I_qi + F^A_qi )                                # inactive rows
F_tq = Σ_u γ_tu F^I_qu + Σ_uvw Γ_tuvw (qu|vw)               # active rows
F_aq = 0                                                     # virtual rows
g_pq = 2 ( F_pq − F_qp )                                     # gradient
```

**Factors of 2 and index orderings differ between textbooks, and between textbooks and any given
code's `dm2` layout.** Do not trust the transcription — including this one. The finite-difference
check in §7.1 is the arbiter, and it is cheap. Build it before building anything on top.

### 2.4 The Hessian, and which step solver to pick

Three viable levels, in build order:

1. **Diagonal Hessian + DIIS / L-BFGS.** The diagonal is available in closed form from `F^I`, `F^A`
   and the orbital energies. Robust, no Hessian-vector machinery, converges in maybe 30–60
   macroiterations. *This is the right first implementation* — and note each macroiteration costs a
   DMRG solve, so 60 of them is a lot of compute even though the orbital math is trivial.
2. **Augmented Hessian (AH) with Hessian-vector products**, solved by Davidson on the
   `(n_rot+1)×(n_rot+1)` bordered matrix. What PySCF, Molpro and ORCA do. Superlinear near
   convergence: 10–20 macroiterations. **The structural fact that matters: one Hessian-vector product
   costs about one Fock build** — you never form the `n_rot²` Hessian.
3. **Full explicit Hessian.** `n_rot²` = 8229² ≈ 6.8·10⁷ doubles = 540 MB at the size above. Only
   worth building for tiny validation systems, where it lets you check the AH product against an
   explicit matrix-vector multiply.

Every level needs a **trust region or level shift**. With DMRG this is not optional — see §6.4.

---

## 3. The integrals you need, and their sizes

This table is the whole cost story of the orbital side. `n_aux ≈ 3–5 N` for density fitting.

| tensor | what for | size | conventional cost | DF cost |
|---|---|---|---|---|
| `(tu\|vw)` | the DMRG Hamiltonian | `n_a⁴` | — | `n_aux·n_a⁴` |
| `h^eff`, `E_core` | ditto | `n_a²` | one core J/K | `n_aux·N²` |
| `(pt\|uv)` "paaa" | gradient (active rows of F) | `N·n_a³` | `N⁴·n_a` | `n_aux·N·n_a³` |
| `(pq\|tu)` "ppaa" | Hessian-vector products | `N²·n_a²` | `N⁴·n_a²`-ish | `n_aux·N²·n_a²` |
| `(pt\|qu)` "papa" | Hessian-vector products | `N²·n_a²` | ditto | ditto |
| `F^I` | gradient, Hessian | `N²` | one core J/K | `n_aux·N²` |

**Use density fitting.** Two reasons, and the second is the important one:

1. Storage. Conventional `(μν\|λσ)` at `N = 500` is 62 GB packed; the DF 3-index tensor at
   `n_aux = 2000` is 2000·500²/2·8 B = 2 GB.
2. **Every operation becomes a dense GEMM.** That is what makes the GPU question even askable — see
   §5. Conventional 4-index transforms are shell-quartet loops with irregular structure; DF
   transforms are `dgemm`.

The DF error (~10⁻⁴ Ha on absolute energies, far less on differences) sits well below DMRG
truncation error at any practical `M`. **But feed the DMRG and the orbital gradient the *same*
Hamiltonian** — mixing exact `(tu|vw)` with DF-based gradients makes the energy non-stationary with
respect to the very orbitals you are optimizing, and the gradient will not go to zero where the
energy is minimal.

---

## 4. Algorithm skeleton

```python
def dmrg_scf(mf, ncas, nelecas, max_bond, tol_g=1e-4):
    C = mf.mo_coeff.copy()
    ncore = (mol.nelectron - sum(nelecas)) // 2
    diis = lib.diis.DIIS()

    for imacro in range(max_cycle):
        # ---- 1. integrals at the current orbitals -------------------- GPU (§5.1)
        B      = df_transform(C, ncore, ncas)          # 3-index, sliced
        h1eff, ecore = core_fock_and_ecore(B, C, ncore)
        eri_act      = assemble_aaaa(B)                # (tu|vw)

        # ---- 2. the DMRG solve ------------------------- GPU, already done
        #        accuracy scheduled from the current gradient norm (§6.5)
        m, nsw = schedule(imacro, norm_g, max_bond)
        drv    = qops.Dmrg(h1eff, eri_act, ecore, sum(nelecas), nelecas[0]-nelecas[1],
                           gpu=True, ooc=True)
        e_tot, dw = drv.compute(max_bond=m, n_sweeps=nsw)
        dm1a, dm1b            = drv.make_rdm1()        # exact pass, ~1 sweep
        dm2aa, dm2ab, dm2bb   = drv.make_rdm2()
        gamma, Gamma = spin_trace(dm1a, dm1b, dm2aa, dm2ab, dm2bb)
        mi = drv.mutual_information()                  # for reordering (§6.3)
        drv.cleanup()

        # ---- 3. gradient ------------------------------- CPU (small)
        FI, FA = inactive_fock(B, C, ncore), active_fock(B, gamma)
        F      = generalized_fock(FI, FA, gamma, Gamma, B)
        g      = pack_nonredundant(2*(F - F.T), ncore, ncas)   # incl. active-active
        norm_g = np.linalg.norm(g)
        if converged(norm_g, dw):                      # threshold tied to dw — §6.2
            break

        # ---- 4. step ----------------------------------- CPU control, GPU Hvp
        kappa = augmented_hessian_solve(g, hvp=lambda x: hessian_vector(x, ...),
                                        level_shift=..., trust_radius=...)
        kappa = diis.update(kappa)

        # ---- 5. update --------------------------------- CPU (N³, trivial)
        C = C @ expm_antisym(unpack(kappa))
        C = reorder_active(C, mi) if reorder_this_cycle(imacro) else C   # §6.3

    return canonicalize(C, gamma)
```

Note what is *not* in the loop: any CI-response coupling. Two-step is forced (§1), so the only
lever on convergence rate is step quality plus the DMRG accuracy schedule.

---

## 5. GPU vs CPU — the actual analysis

### 5.1 Cost model

Flop counts per macroiteration, with a worked example at **`N = 500`, `n_a = 30`, `n_aux = 2000`,
`n_rot ≈ 10⁴`, `M = 2000`**. CPU at ~100 GFLOP/s fp64 sustained, A100 at ~15 TFLOP/s fp64.

| step | flops | CPU | A100 | GPU verdict |
|---|---|---|---|---|
| DF 3-index AO→MO (`B_L,pq` slices) | `~n_aux·N²·n_a` ≈ 1.5·10¹⁰ | 0.15 s | ~1 ms | ✅ pure GEMM |
| `ppaa` / `papa` assembly | `~n_aux·N²·n_a²` ≈ 4.5·10¹¹ | 4.5 s | 30 ms | ✅ **best single win** |
| `(tu\|vw)` | `n_aux·n_a⁴` ≈ 1.6·10⁹ | 16 ms | ~1 ms | ⚪ too small to matter |
| core J/K, `F^I`, `F^A` | `~n_aux·N²` ≈ 5·10⁸ | 5 ms | ~1 ms | ⚪ marginal |
| generalized Fock (Γ contraction) | `~N·n_a⁴` ≈ 4·10⁸ | 4 ms | ~1 ms | ⚪ marginal |
| Hessian-vector products, ×30 Krylov | 30 × ~10⁹ ≈ 3·10¹⁰ | 0.3 s | 2 ms | 🟡 worth it at large N |
| AH/Davidson subspace algebra | `n_rot·n_krylov²` ≈ 10⁷ | ~1 ms | *slower* | ❌ CPU |
| `expm(κ)`, canonicalization, eig | `~N³` ≈ 1.3·10⁸ | ~50 ms | ~50 ms | ❌ CPU (latency-bound) |
| **orbital side total** | | **≈ 5 s** | **≈ 0.1 s** | |
| **DMRG solve + RDM pass** | | | **minutes → hours** | ✅ already GPU |

The last two rows are the point. Even with a *fully CPU* orbital optimizer, at CAS(30,30)/M=2000 the
orbital side is **~5 s against a DMRG solve measured in minutes to hours** — well under 1%. Porting
it to the GPU converts 5 s into 0.1 s and changes total runtime by nothing measurable. Note also that
`expm` and the eigendecompositions do not shrink on the GPU at all, so they set a floor on the
orbital side regardless.

### 5.2 What is genuinely GPU-efficient

Criteria: dense, regular, high arithmetic intensity, big enough that kernel-launch and transfer
latency vanish.

- **DF integral transformations and `ppaa`/`papa` assembly.** Chains of large `dgemm`s. The one place
  the orbital side has real flops. Do this first *if* profiling says the orbital side matters at all.
- **Hessian-vector products**, if implemented as J/K-like builds on transition densities — same GEMM
  shape, ~30 per macroiteration.
- **Everything already inside the DMRG**: matvec, renormalization, the RDM pass. Done, and it is
  where ≥95% of the time goes.
- **AO ERI evaluation**, if you ever leave DF — but do not write those kernels. Use
  [gpu4pyscf](https://github.com/pyscf/gpu4pyscf) (GPU DF-JK and `int3c2e`). Writing competitive
  Rys-quadrature GPU kernels is a project on the scale of this whole repo.

### 5.3 What must stay on the CPU

- **`expm(κ)`, eigendecompositions, SVD, canonicalization, natural orbitals.** `N³` at `N ≈ 500` is
  ~50 ms; cuSOLVER launch + transfer overhead is comparable, and these are numerically delicate
  (orthonormality of `C` must hold to machine precision or the next macroiteration is garbage).
  No upside, real downside.
- **The AH/Davidson subspace algebra.** Krylov subspace of ~30 vectors, `n_rot ≈ 10⁴` → the
  projected matrices are 30×30. Pure latency.
- **All control flow**: trust-region accept/reject, level-shift updates, DIIS, convergence tests, the
  bond-dimension schedule. Branchy, tiny, and the place bugs live — keep it inspectable.
- **Orbital ordering / reordering** (§6.3): graph algorithms on an `n_a × n_a` matrix. Milliseconds.
- **Packing/unpacking the non-redundant blocks.** Index bookkeeping; a few thousand elements.

### 5.4 Precision and determinism — two hard constraints

- **fp64 everywhere near convergence, no exceptions.** Converged orbital gradients are ~10⁻⁵–10⁻⁶;
  extracting that from a Fock matrix built in TF32 (~10⁻³ relative) is impossible. A defensible
  *mixed* scheme: fp32/TF32 integral transforms for the first few macroiterations while `|g| > 10⁻²`,
  fp64 from then on — but only if profiling showed the transform mattered, and gate it behind an
  explicit flag with an fp64 fallback.
- **This repo guarantees bit-determinism run-to-run** (README, and `gemm_streams`/deterministic
  matvec in [docs/api.md](docs/api.md)). Any GPU code added here must preserve it: no atomic
  accumulation, no non-deterministic reduction order, fixed batching independent of the number of
  ranks. It would be easy to lose that property in an integral transform and hard to notice.

### 5.5 Where the wins actually are

In priority order, by expected wall-clock saved:

1. **Fewer DMRG calls.** AH over steepest-descent turns ~50 macroiterations into ~15. At minutes-to-hours
   per macroiteration that is the single biggest lever available, and it is *pure CPU work*.
2. **Seed each DMRG from the previous MPS** (§6.5). Near convergence the orbitals barely move, so
   the previous MPS is an excellent initial guess; warm-up could be skipped and sweeps cut. Needs a
   C++ change — the highest-value engine feature for this workflow.
3. **Schedule DMRG accuracy against `|g|`.** Early macroiterations do not need M=2000 or tight
   `e_conv`; the orbital gradient cannot exploit that precision yet. Potentially several× on the
   early iterations, for a few lines of Python.
4. **Orbital ordering from mutual information** (§6.3). Better ordering means lower energy at fixed
   `M`, i.e. a cheaper DMRG for the same accuracy. Cheap to implement, DMRG-specific.
5. **GPU the integral transform.** Only after profiling, and only if §8's crossover applies.

---

## 6. DMRG-specific complications a CASSCF textbook will not warn you about

### 6.1 Active-active rotations are not redundant

For a full-CI active space the energy is invariant under active-active rotations; for an MPS at
finite `M` it is not — the same active space in a different basis has a different optimal MPS energy.
So the `n_a(n_a−1)/2` active-active parameters are real degrees of freedom, and they are also the
ones that interact with orbital ordering (§6.3). Including them is what PySCF's
`internal_rotation = True` does. Consequence for validation: the `M → ∞` invariance under
active-active rotation is a *test* (§7.3), not an assumption you may build on.

### 6.2 The RDMs have a noise floor, so the gradient does too

`γ` and `Γ` come from a truncated MPS and carry an error that scales with the discarded weight `dw`.
The orbital gradient inherits it. Two practical consequences:

- **Tie the convergence threshold to `dw`.** Driving `|g|` below the RDM noise level is chasing
  truncation artifacts; the optimizer will wander. Use something like
  `tol_g = max(tol_g_floor, C·√dw)`, calibrate `C` empirically, and log both numbers every
  macroiteration. `compute()` returns `dw` precisely so this is possible.
- **The gradient is only approximately a true derivative.** The generalized-Fock expression assumes
  the CI problem is solved exactly, so `∂E/∂c = 0` and Hellmann–Feynman applies. An MPS at finite `M`
  is not stationary in that sense, leaving a residual error in `g` of the same order. Legitimate at
  converged-in-`M`; a real error at small `M`. Be explicit about it rather than surprised by it.

### 6.3 Orbital ordering is a free optimization variable — and the engine already supports it

DMRG cost and accuracy at fixed `M` depend on where orbitals sit along the chain: strongly entangled
orbitals should be near each other. CASSCF has no such variable. The standard recipe:

1. Take the mutual-information matrix `I_pq` — `drv.mutual_information()` returns exactly the
   Block2/QCMaquis convention ([docs/api.md](docs/api.md)).
2. Build the graph Laplacian of `I` and take the **Fiedler vector** (second-smallest eigenvector);
   sorting by it minimizes a weighted bandwidth. `n_a × n_a` eigenproblem — microseconds.
3. Permute the active orbitals accordingly and rebuild `(tu|vw)`.

Do it every few macroiterations, not every one: reordering invalidates any MPS reuse (§6.5) and
interacts with DIIS history. Worth measuring the energy drop at fixed `M` — for strongly correlated
active spaces it can beat a macroiteration's worth of orbital rotation.

### 6.4 Trust-region logic must tolerate DMRG noise

Standard trust-region control compares predicted against actual energy change and shrinks the radius
when they disagree. With DMRG, "actual" carries noise from truncation *and* from sweep-count
variation, and DMRG energies at fixed `M` are not monotone in small orbital changes. A naive
implementation will reject good steps and collapse the radius. Mitigations: compare against a
tolerance widened by the DMRG uncertainty (~`dw`-scaled); require several consecutive disagreements
before shrinking; never shrink on a change smaller than the DMRG noise.

### 6.5 The one engine feature worth adding: MPS seeding

The session constructor fixes the integrals ([session.hpp](include/qops/session.hpp#L65)) — new
orbitals mean a **new `Dmrg` object**, and `project()` only changes bond dimension within an
existing session. So every macroiteration currently starts from scratch: full warm-up, full sweep
schedule. Near convergence, where the orbital step is tiny, that is almost pure waste.

What would help: **construct a session with a new Hamiltonian but seed the warm-up from a previously
retained MPS.** The bond structure is identical (same `n_a`, same sectors); only the integrals
change. That is not the same as the portable save/load [plan.md](plan.md) declared out of scope — an
in-process handoff between two sessions would already capture most of the benefit, and is the natural
thing to build once the optimizer lives in the same process as the engine.

Rough expected payoff: if seeding cuts a converged-regime macroiteration from 8 sweeps plus warm-up
down to 2–3 sweeps, that is a 2–3× on the back half of the optimization — larger than anything else
on this list.

---

## 7. Validation strategy

Ordered by how much of a bug it catches per minute spent.

### 7.1 Finite-difference gradient (do this first, before any step solver)

```python
for k in range(n_rot):
    kappa = np.zeros(n_rot); kappa[k] = h            # h ~ 1e-4
    e_plus  = energy_at(C @ expm_antisym(unpack(+kappa)))   # frozen RDMs? NO — re-solve
    e_minus = energy_at(C @ expm_antisym(unpack(-kappa)))
    assert abs((e_plus - e_minus)/(2*h) - g[k]) < 1e-6
```

Use a tiny system where DMRG is exact — H4/STO-3G with `ncas = nmo` at `M = 200` reproduces FCI, so
truncation noise cannot contaminate the comparison. This single test catches every factor-of-2, every
transposed index, and every wrong RDM convention in §2.3. Without it, expect days of confusion.

### 7.2 Energies against PySCF CASSCF

H6 chain CAS(6,6) and N₂ CAS(8,8): our optimizer at large `M` must reproduce `mcscf.CASSCF` total
energies to ~10⁻⁸ and converge to the same orbitals up to a redundant rotation. Keep the
[plan.md](plan.md) fcisolver path working in parallel — it is the reference, and comparing the two on
the same molecule isolates *optimizer* bugs from *engine* bugs.

### 7.3 Invariance tests (cheap, and they catch structural errors)

- Energy invariant under **core-core** and **virtual-virtual** rotations — always, at any `M`. If not,
  the redundancy classification or the packing is wrong.
- Energy invariant under **active-active** rotation **only as `M → ∞`**. Use this both as a
  correctness check at large `M` and as a measure of finite-`M` sensitivity at production `M`.
- Gradient must vanish at PySCF's converged CASSCF orbitals (at large `M`). A sharp, absolute test.

### 7.4 Hessian-vector products against an explicit Hessian

On a system small enough to form the full `n_rot²` Hessian by finite-differencing the gradient,
check `hvp(x)` column by column. Do it once, keep it as a regression test.

---

## 8. When the GPU conclusion flips

§5's "orbital side is negligible" holds for **large active space, moderate basis**. It reverses when:

| regime | what dominates | action |
|---|---|---|
| `n_a ≈ 30–50`, `N ≈ 100–300`, `M ≥ 1000` | DMRG, overwhelmingly | leave the orbital side on CPU |
| `N ≳ 1000` with modest `n_a` | `ppaa`/`papa` transform (`N²n_a²n_aux` grows as `N³`) | GPU the DF transform; use gpu4pyscf |
| small `n_a` (≤ 12), large basis | DMRG is seconds; integrals dominate | this is CASSCF territory — use PySCF's CASSCF. **Not gpu4pyscf's: it has no MCSCF layer at all**, see §9.1 |
| many macroiterations, tight `tol_g` | number of DMRG calls | §5.5 items 1–3, all CPU-side |

**Decide by measurement, not by this table.** The first thing to build after the gradient is a
per-macroiteration timing breakdown — integral transform / DMRG solve / RDM pass / gradient / step —
printed every cycle. The engine already has a profiling tree (`profiling=1..3`,
[docs/api.md](docs/api.md)); mirror that granularity on the orbital side and the answer becomes
obvious for each system rather than argued in the abstract.

---

## 9. What to reuse instead of writing

Writing "from scratch" should mean the optimizer, not the infrastructure:

| need | reuse |
|---|---|
| AO integrals, DF 3-index tensors | `pyscf.gto`, `pyscf.df` |
| AO→MO transforms (CPU reference) | `pyscf.ao2mo`, `pyscf.mcscf.mc_ao2mo` |
| GPU DF-JK, GPU `int3c2e` | `gpu4pyscf` — do **not** write ERI kernels |
| `h^eff`, `E_core` | `pyscf.mcscf.casci.h1e_for_cas` |
| DIIS | `pyscf.lib.diis.DIIS` |
| `expm` of antisymmetric matrices | `scipy.linalg.expm`, or eigendecomposition of `iκ` |
| reference CASSCF for validation | `pyscf.mcscf.CASSCF` + the [plan.md](plan.md) fcisolver |
| the DMRG solve, RDMs, MI, entropies | `_dmrg_qops` — already GPU-resident |

What is genuinely ours to write: §2.3 gradient, §2.4 step solver, §4 loop, §6 DMRG-specific handling.

### 9.1 gpu4pyscf — what it actually covers, checked

The reuse row above is right; the §8 row was not, and has been corrected. **gpu4pyscf accelerates
the AO/SCF layer and has no MCSCF at all** — `gpu4pyscf/mcscf` is a 404. Checked against the
source tree at master rather than the README, which simply omits the topic.

| module | contents |
|---|---|
| `grad/` | `rhf rks uhf uks ucdft` + TD variants — **no `casci`, no `casscf`, no `ucasci`** |
| `hessian/` | `rhf rks uhf uks` — the same coverage as CPU PySCF |
| `scf/` | `hf uhf rohf ghf`, `jk`, `int4c2e`, `cphf`, `ucphf` |
| `fci/` | `direct_spin1.py`, and nothing else |
| `df/ dft/ cc/ mp/ tdscf/ solvent/ geomopt/ nac/ pbc/ x2c/` | present |

`_patch_pyscf.py`, which back-patches CPU PySCF, touches `to_gpu` hooks, solvent and PBC — and
**nothing in `mcscf` / `CASSCF` / `CASCI` / `fcisolver`**. So the `to_gpu = lib.to_gpu` line on
`mcscf.CASCI` (`casci.py:1195`) is a hook with no target on the other side.

Three consequences:

- **The transform that feeds the solver stays on the CPU.** `get_h1eff()` / `get_h2eff()` are
  `mcscf` methods, so the per-macroiteration AO→MO active-space transform — the one place §5.2
  says the orbital side has real flops — has no GPU path here. Getting it on the GPU means
  writing it against `gpu4pyscf.df` yourself, which is §5.2's work item, not a library call.
  It also leaves #6 (`get_h1eff` not byte-reproducible under threaded BLAS) exactly where it is.
- **Directly reusable**: `scf/uhf.py` + `scf/jk.py` + `df/` for the mean field and J/K, and
  `grad/uhf.py` for the derivative integrals (`int2e_ip1`), `hcore_generator`, `grad_nuc` and the
  overlap-derivative machinery — the base class any CAS gradient inherits from. See
  [ucasscf-gradients.md](ucasscf-gradients.md) §8, where that maps onto the AO-side sections and
  onto none of the MCSCF ones.
- **`fci/direct_spin1.py`** is a GPU FCI. Not a production path, but PySCF FCI is the validation
  oracle nearly everywhere in this repo, so it could speed the suite.

#### The two multi-GPU models are mutually exclusive

`gpu4pyscf/lib/multi_gpu.py` is **single-process, all-visible-devices**: CuPy `Device` contexts
driven by a `ThreadPoolExecutor`, work spread by `map()` (static round-robin or dynamic pull),
results merged by `array_reduce()` as a tree-reduce over **peer-to-peer** transfers, device
N → N−1 → … → 0. No MPI, no NCCL. Experimental, and only for direct SCF and density fitting.
Single node — P2P/NVLink, with no multi-node path.

That is the opposite of this engine's contract: one GPU per MPI rank, NCCL / CUDA-aware MPI,
multi-node, and enforced at startup by `_check_one_gpu_per_rank` (`d677054`). Under
`mpirun -n 4`:

* **gpu4pyscf confined to one device per rank** composes fine. Each rank redundantly runs its own
  SCF on its own card — which is what already happens on the CPU — and `sync_orbitals` makes rank
  0 authoritative regardless.
* **gpu4pyscf grabbing every device in every rank** is precisely the oversubscription `d677054`
  exists to prevent: measured there as three ranks piling onto card 0, NCCL disabling itself on
  the duplicate-device check, and an indefinite hang.

So it is gpu4pyscf's multi-GPU *or* this engine's multi-rank, never both in one phase. The
composable split is SCF on one rank across all cards → broadcast → DMRG one GPU per rank;
`sync_orbitals` already makes rank 0 authoritative, but the shortcut constructors are collective
(`python/README.md` §7) and the two phases want different `CUDA_VISIBLE_DEVICES` regimes inside a
single job, which most launchers make awkward.

#### How to compose them anyway, and why it is not worth doing

Both regimes are reachable without patching either project. The recipes are recorded so they are
not re-derived, and the arithmetic so it is not re-attempted.

**Single GPU per rank — free, and the escape hatch already exists.**

```bash
export CUDA_VISIBLE_DEVICES=$OMPI_COMM_WORLD_LOCAL_RANK    # or $SLURM_LOCALID
```
```python
DMRGCI(..., gpu_device=0)      # explicit: the binding makes cuda_device_count() == 1
```

The explicit `gpu_device=0` is load-bearing, and the failure without it misleads. Per-rank binding
makes `cuda_device_count()` return 1 on every rank, while `resolved_gpu_device()` falls back to
`local_rank()` when the kwarg is `None` — so rank 1 resolves device 1 against 1 visible device and
`_check_one_gpu_per_rank` raises, complaining about a layout that is in fact correct. Passing it is
exactly the "deliberate statement about placement" that guard already declines to overrule.

**Multi-GPU for the mean field — phased, still no patch.** Do not bind `CUDA_VISIBLE_DEVICES` at
all; every rank then sees all N cards and the guard passes on `local_rank < ndev`. Rank 0 runs the
SCF through gpu4pyscf across all N GPUs while the others hold a barrier, `sync_orbitals` broadcasts
as it already does, and DMRG then proceeds with `gpu_device = local_rank`. Two snags:

* **gpu4pyscf has no device-selection API.** `num_devices` is set at import from
  `getDeviceCount()`, and `multi_gpu.map()` walks `range(num_devices)`. Shrinking it to 1 pins to
  device **0**, not to "this rank's device" — so `CUDA_VISIBLE_DEVICES` is the only per-rank
  confinement available.
* **Ranks other than 0 still need an `mf` of the right shape** to hand to the collective `DMRGSCF`
  constructor, since `sync_orbitals` broadcasts values and not shapes. An unrun `scf.UHF(mol)` with
  `mo_coeff` preallocated works, and is ugly.

**The arithmetic that settles it.** The SCF is a one-time prologue, while DMRG-CASSCF wall clock is
macroiterations — each a full warm-up plus sweep schedule, there being no MPS restart (#10) — and
gpu4pyscf does not touch the per-macroiteration AO→MO transform at all, that being an `mcscf`
method. So multi-GPU here accelerates a prologue by at most N×: at a 5% SCF share, four GPUs return
under 4%. The regime where integrals genuinely dominate is large basis with a small active space,
which §8 already routes away from DMRG.

**So take the single-GPU-per-rank composition, which costs nothing. If profiling then says the
orbital side matters, spend the effort on the AO→MO transform (§5.2) — that one is
per-macroiteration, and no library provides it.**
That is a few hundred lines of numpy plus the scheduling logic — small, and almost entirely CPU.

---

## 10. Milestones

| # | deliverable | GPU? | gate |
|---|---|---|---|
| 0 | timing breakdown harness + PySCF reference path working | — | reproduces `mcscf.CASSCF` energies |
| 1 | integrals + energy + **gradient**, no optimizer | CPU | §7.1 finite-difference agreement |
| 2 | diagonal-Hessian + DIIS loop, active-active included | CPU | §7.2 H6 CAS(6,6) vs PySCF |
| 3 | `dw`-tied convergence + DMRG accuracy schedule (§6.2, §5.5.3) | CPU | fewer/cheaper DMRG calls at equal final energy |
| 4 | augmented Hessian with Hessian-vector products | CPU | §7.4; macroiteration count drops ~3× |
| 5 | MI-based orbital reordering (§6.3) | CPU | lower energy at fixed `M` |
| 6 | **MPS seeding across macroiterations** (§6.5) | C++ | 2–3× on converged-regime macroiterations |
| 7 | GPU DF transform, *if* milestone 0 justifies it | GPU | end-to-end wall clock, fp64, determinism preserved |

Milestones 1–5 are pure CPU Python and cover the entire useful optimizer. The only GPU work worth
scheduling is milestone 6 (in the engine, not the optimizer) and milestone 7 (conditional on
measurement). That ordering *is* the answer to "what should be GPU-optimized".
