# Analytic nuclear gradients for UCASSCF — implementation specification

**Status: not implemented, anywhere.** PySCF 2.14.0 has no `UCASSCF` nuclear gradient —
`UCASSCF` inherits `CASBase.nuc_grad_method`, which is a bare `raise NotImplementedError`
(`mcscf/casci.py:1103`). This document is the complete set of equations needed to write one,
plus the conventions, the validation plan, and the two upstream blockers. Tracked in
[issue #11](https://github.com/Algorithmiq/gpu-dmrg/issues/11).

Scope: **gradients only**. Analytic second derivatives are deliberately out — PySCF has no
CASSCF Hessian for any reference (`pyscf/hessian/` is `rhf`/`rks`/`uhf`/`uks` only), and for an
MPS solver they would need transition RDMs, a spin-resolved 3-RDM and a linear-response solver
the engine does not have. The practical route to a Hessian is central finite differences of the
analytic gradients below.

---

## 0. Why only the RDMs are needed

Write the energy as $E(c, \kappa, R)$ with $c$ the CI/MPS parameters, $\kappa$ the orbital
rotations, and $R$ the nuclear coordinates. The total derivative is

$$\frac{dE}{dR_A} \;=\; \left.\frac{\partial E}{\partial R_A}\right|_{c,\kappa}
\;+\; \frac{\partial E}{\partial c}\frac{dc}{dR_A}
\;+\; \frac{\partial E}{\partial \kappa}\frac{d\kappa}{dR_A}$$

At a converged CASSCF both response terms vanish — $\partial E/\partial c = 0$ because the
wavefunction is variational, $\partial E/\partial \kappa = 0$ because the orbitals are. This is
the **generalized Hellmann–Feynman theorem**, and it is the entire reason an opaque MPS is
admissible: no coupled-perturbed CI is needed, and the wavefunction enters only through
$\gamma^\sigma$ and $\Gamma^{\sigma\tau}$.

Two things this does **not** mean:

1. **It is not the bare Hellmann–Feynman force.** The AO basis is atom-centred and rides on the
   nuclei, so $\partial E/\partial R|_{c,\kappa}$ still contains derivative integrals *and* the
   Pulay term $-\sum W\,S^{(A)}$. Omitting the latter in a Gaussian basis is wrong at the
   ~0.1 a.u. level.
2. **Stationarity must actually hold.** See §7 — for a truncated MPS it does not hold in the
   active–active block unless `internal_rotation` is on, and `UCASSCF` cannot switch it on.

For DMRG the stationarity is on the **MPS manifold at fixed $M$**, so the result is the exact
analytic derivative of the DMRG variational energy at that $M$ — not of the exact CASSCF energy.
That is the right object for geometry work provided $M$ is held fixed along the path.

---

## 1. Notation and conventions

| symbol | meaning |
|---|---|
| $\sigma,\tau \in \{\alpha,\beta\}$ | spin labels |
| $\mu\nu\lambda\kappa$ | AO indices |
| $i,j$ / $t,u,v,w$ / $a,b$ / $p,q$ | inactive / active / virtual / general MO indices |
| $C^\alpha, C^\beta$ | the two MO coefficient matrices |
| $n_c^\alpha, n_c^\beta$ | inactive counts — **a tuple in `UCASSCF`, and they may differ** |
| $n_a$ | active orbitals, the *same* count for both spins |
| $\gamma^\sigma_{tu}$ | active 1-RDM, `make_rdm1s` convention $\gamma_{tu} = \langle a^\dagger_u a_t\rangle$ |
| $\Gamma^{\sigma\tau}_{tuvw}$ | active 2-RDM, `make_rdm12s` convention; blocks $\alpha\alpha,\ \alpha\beta,\ \beta\beta$ |
| $(pq\vert rs)$ | chemist notation |
| $X^{(A)}$ | $\partial X/\partial R_A$, derivative AO integrals |

Two conventions that are the usual source of factor errors:

* **No factor of 2 anywhere.** Every $2$ in the restricted code is double occupancy of a
  spatial orbital and disappears here.
* **The $\alpha\beta$ 2-RDM block is counted once, with coefficient 1**, while the same-spin
  blocks carry $\tfrac12$:

  $$E_2^{\text{act}} = \tfrac12\!\sum_{tuvw}\!\Big[(tu\vert vw)_{\alpha\alpha}\Gamma^{\alpha\alpha}_{tuvw} + (tu\vert vw)_{\beta\beta}\Gamma^{\beta\beta}_{tuvw}\Big] \;+\; \sum_{tuvw}(tu\vert vw)_{\alpha\beta}\,\Gamma^{\alpha\beta}_{tuvw}$$

  This is consistent with the spin-traced form used by the repo's energy-reconstruction
  invariant, since $\Gamma^{\text{traced}} = \Gamma^{\alpha\alpha} + \Gamma^{\beta\beta} + \Gamma^{\alpha\beta} + (\Gamma^{\alpha\beta})^{T}$ contracted with $\tfrac12$.

---

## 2. Densities

$$D^{c\sigma}_{\mu\nu} = \sum_{i}^{n_c^\sigma} C^\sigma_{\mu i}C^\sigma_{\nu i}
\qquad
D^{a\sigma}_{\mu\nu} = \sum_{tu} C^\sigma_{\mu t}\,\gamma^\sigma_{tu}\,C^\sigma_{\nu u}
\qquad
D^{\sigma} = D^{c\sigma} + D^{a\sigma}$$

with $D^{X,\text{tot}} = D^{X\alpha} + D^{X\beta}$ for $X \in \{c, a\}$.

## 3. Fock matrices

UHF convention: the Coulomb term sums both spins, the exchange term does not, and neither
carries a $\tfrac12$.

$$J^{X}_{\mu\nu} = \sum_{\lambda\kappa}(\mu\nu\vert\lambda\kappa)\,D^{X,\text{tot}}_{\lambda\kappa}
\qquad
K^{X\sigma}_{\mu\nu} = \sum_{\lambda\kappa}(\mu\kappa\vert\lambda\nu)\,D^{X\sigma}_{\lambda\kappa}$$

**Inactive (core) Fock** and **active Fock**:

$$F^{c\sigma} = h + J^{c} - K^{c\sigma}
\qquad\qquad
F^{a\sigma} = J^{a} - K^{a\sigma}$$

The inactive energy, for reference and for the reconstruction check:

$$E_{c} = \tfrac12\sum_\sigma \operatorname{tr}\!\big[D^{c\sigma}\,(h + F^{c\sigma})\big]$$

and the active-space effective one-electron integrals — exactly what `UCASCI.get_h1eff()`
returns, and what the DMRG solver is handed:

$$\tilde h^{\sigma}_{tu} = \sum_{\mu\nu} C^\sigma_{\mu t}\,F^{c\sigma}_{\mu\nu}\,C^\sigma_{\nu u}$$

## 4. Generalized Fock — spin-resolved

The central new object. Built in the MO basis, one matrix per spin, over occupied
(inactive + active) columns only:

$$\boxed{\;F^{\mathrm{gen},\sigma}_{pi} \;=\; F^{c\sigma}_{pi} + F^{a\sigma}_{pi}\;}\qquad i \in \text{inactive}$$

$$\boxed{\;F^{\mathrm{gen},\sigma}_{pt} \;=\; \sum_{u} F^{c\sigma}_{pu}\,\gamma^{\sigma}_{ut}
\;+\; \sum_{\tau}\sum_{uvw} (p^\sigma u^\sigma \vert v^\tau w^\tau)\,\Gamma^{\sigma\tau}_{tuvw}\;}\qquad t \in \text{active}$$

$$F^{\mathrm{gen},\sigma}_{pa} = 0 \qquad a \in \text{virtual}$$

Compare the restricted code (`pyscf/grad/casscf.py`), where the inactive block carries the
`* 2` that vanishes here:

```python
gfock[:, :ncore]         = (mo_occ.T @ (h1 + vhf_c + vhf_a) @ mo_core) * 2
gfock[:, ncore:nocc]     =  mo_occ.T @ (h1 + vhf_c) @ mo_cas @ casdm1
gfock[:, ncore:nocc]    += numpy.einsum('uviw,vuwt->it', aapa, casdm2)
```

> **Implementation item not present in the restricted code.** The $\tau$ sum in the active block
> needs the **mixed-spin integral block** $(p^\alpha u^\alpha \vert v^\beta w^\beta)$ — an
> AO→MO transform with *different* coefficient matrices on the two electron pairs. The restricted
> `aapa` becomes two arrays per spin (same-spin and opposite-spin), and the opposite-spin one has
> no restricted analogue to copy from.

## 5. Energy-weighted density (the Pulay carrier)

$$W^{\sigma}_{\mu\nu} \;=\; \sum_{pq} C^{\sigma}_{\mu p}\;
\frac{F^{\mathrm{gen},\sigma}_{pq} + F^{\mathrm{gen},\sigma}_{qp}}{2}\;C^{\sigma}_{\nu q}$$

The symmetrization is required: $F^{\mathrm{gen}}$ is not symmetric away from a stationary
point, and its antisymmetric part *is* the orbital gradient,

$$g^{\sigma}_{pq} \;\propto\; F^{\mathrm{gen},\sigma}_{pq} - F^{\mathrm{gen},\sigma}_{qp}$$

which is the quantity that must vanish for §0 to hold. Computing it costs nothing extra and is
the cheapest available check that the gradient is meaningful — see §7.

## 6. AO two-particle density

Decomposed by how many indices are active. In practice only the third term is materialized; the
first two are contracted as J/K builds against the derivative integrals.

**Core–core:**

$$d^{cc}_{\mu\nu\lambda\kappa} = D^{c,\text{tot}}_{\mu\nu}D^{c,\text{tot}}_{\lambda\kappa}
\;-\;\sum_\sigma D^{c\sigma}_{\mu\kappa}D^{c\sigma}_{\lambda\nu}$$

**Core–active cross terms:**

$$d^{ca}_{\mu\nu\lambda\kappa} = D^{c,\text{tot}}_{\mu\nu}D^{a,\text{tot}}_{\lambda\kappa}
+ D^{a,\text{tot}}_{\mu\nu}D^{c,\text{tot}}_{\lambda\kappa}
\;-\;\sum_\sigma\Big(D^{c\sigma}_{\mu\kappa}D^{a\sigma}_{\lambda\nu}
+ D^{a\sigma}_{\mu\kappa}D^{c\sigma}_{\lambda\nu}\Big)$$

**Active–active** — the only genuinely correlated piece:

$$d^{aa}_{\mu\nu\lambda\kappa} = \sum_{\sigma\tau}\sum_{tuvw}
C^{\sigma}_{\mu t}C^{\sigma}_{\nu u}C^{\tau}_{\lambda v}C^{\tau}_{\kappa w}\,
\Gamma^{\sigma\tau}_{tuvw}$$

> **This is where the bugs live.** $\Gamma^{\alpha\alpha}$ and $\Gamma^{\beta\beta}$ retain the
> 4-fold permutational symmetry that the restricted code exploits via `lib.pack_tril` and
> `ao2mo._ao2mo.nr_e2`. $\Gamma^{\alpha\beta}$ **does not** — it is symmetric under
> $(tu)\leftrightarrow(ut)$ and $(vw)\leftrightarrow(wv)$ separately, but *not* under
> $(tu)\leftrightarrow(vw)$, because the two index pairs belong to different spins. The
> restricted `casdm2_cc = casdm2 + casdm2.transpose(0,1,3,2)` symmetrization and the
> `dm2buf[:, diag_idx] *= .5` diagonal correction both have to be rederived per block. Nothing
> short of finite differences catches an error here: the energy is unaffected, and every RDM
> trace and structural bound still holds.

## 7. The gradient

$$\boxed{\;
\frac{dE}{dR_A} =
\sum_\sigma\sum_{\mu\nu} D^{\sigma}_{\mu\nu}\,h^{(A)}_{\mu\nu}
\;+\;\tfrac12\!\!\sum_{\mu\nu\lambda\kappa}\!\! d_{\mu\nu\lambda\kappa}\,(\mu\nu\vert\lambda\kappa)^{(A)}
\;-\;\sum_\sigma\sum_{\mu\nu} W^{\sigma}_{\mu\nu}\,S^{(A)}_{\mu\nu}
\;+\;\frac{\partial V_{nn}}{\partial R_A}\;}$$

with $d = d^{cc} + d^{ca} + d^{aa}$ from §6. The three electronic terms are, in order: the
one-electron derivative integrals, the two-electron derivative integrals, and the **Pulay /
basis-set-response** term. The AO derivative integrals needed are `int1e_ipovlp`,
`int1e_ipkin`, `int1e_ipnuc`, `int1e_iprinv` and `int2e_ip1` — all already used by
`pyscf/grad/uhf.py`.

### The internal-rotation caveat

$\partial E/\partial\kappa = 0$ must hold **for every rotation in the parameter space**. PySCF
excludes active–active rotations by default because for an exact CI in the active space they are
redundant — PySCF asserts this itself as a shortcut (`mcscf/umc1step.py:248`):

```python
if casscf.ncas == nmo and not casscf.internal_rotation:
    return True, e_tot, e_cas, fcivec, mo      # nothing left to optimize
```

**A truncated MPS breaks that redundancy.** At finite $M$ the active-space energy depends on
rotations within the active space, so $\partial E/\partial\kappa_{\text{act-act}} \neq 0$ at
what CASSCF calls convergence and the gradient above is missing a contribution. The term
vanishes as $dw \to 0$ and grows with truncation — largest exactly in the production regime.
Upstream dmrgscf says the same, in
[`examples/31-cr2_scan/cr2-scan.py`](https://github.com/pyscf/dmrgscf/blob/a03f7b6c67c61626f129e9c0c771016c14912400/examples/31-cr2_scan/cr2-scan.py#L100)
(CAS(12,42) at `maxM = 4000`):

```python
mc1.internal_rotation = True
# Enable internal rotation since the bond dimension of DMRG calculation is
# small, the active space energy can be optimized wrt to the orbital rotation
# within the active space.
```

The restricted switch is one line in `uniq_var_indices` (`mcscf/mc1step.py:947`):

```python
if self.internal_rotation:
    mask[ncore:nocc, ncore:nocc][numpy.tril_indices(ncas, -1)] = True
```

**But `UCASSCF` raises on it** (`mcscf/umc1step.py:507`):

```python
if self.internal_rotation:
    raise NotImplementedError('internal_rotation')
```

So implementing the gradient alone does not deliver a trustworthy unrestricted force at
production bond dimension. `uniq_var_indices` must be implemented too — a far smaller job, but
on the critical path.

Note that `internal_rotation` only covers the *continuous* part. An MPS is a 1D chain, so the
truncated energy also depends on orbital **ordering** along it, a discrete problem this flag does
not touch.

This repo already states the physics independently, from the other direction —
[`orbital-optimization.md`](orbital-optimization.md) §6.1 ("Active-active rotations are not
redundant"), written for a native orbital optimizer rather than for PySCF's. What is new here is
that `UCASSCF` cannot switch them on at all, and that the gradient is what makes the omission
*observable* rather than merely suboptimal.

On accelerating the AO side of any of this with gpu4pyscf, see
[`orbital-optimization.md`](orbital-optimization.md) §9.1: it supplies `grad/uhf.py` as a base
class and nothing whatsoever of §4–§6 above, and its multi-GPU model does not compose with one
GPU per MPI rank.

---

## 8. Porting delta from `grad/casscf.py`

`pyscf/grad/casscf.py` is the right template: 233 lines, self-contained, its own AO loop, **zero
`cphf`** — because CASSCF needs no orbital response. (`grad/ucasci.py` is *not* a template: it is
an RDM repack plus a `temporary_env` that disguises the CAS as a UCCSD active space and delegates
to `grad/uccsd.py`, response solve included.)

| piece | restricted | unrestricted |
|---|---|---|
| RDMs | `make_rdm12` → 1 + 1 | `make_rdm12s` → 2 + 3 blocks |
| `ncore` | `int` | **tuple** $(n_c^\alpha, n_c^\beta)$, may differ |
| `mo_coeff` | `(nao, nmo)` | `(mo_a, mo_b)` |
| core density | `mo_core @ mo_core.T * 2` | per spin, no factor 2 |
| `vhf_c` | `vj[0] - vk[0] * .5` | $J^c$ over both spins, $-K^{c\sigma}$, no $\tfrac12$ |
| `gfock` | one `(nocc, nocc)` | two spin blocks; §4 |
| `aapa` | one array | two per spin — **including the mixed-spin transform with no restricted analogue** |
| `dme0` | one | $W^\alpha + W^\beta$ |
| $d^{aa}$ → AO (`nr_e2`, `pack_tril`) | one 4-fold-symmetric block | three blocks; $\alpha\beta$ has different symmetry (§6) |
| atom loop / `int2e_ip1` | one contraction | sum over spin blocks |
| `frozen` | `raise NotImplementedError` | keep the restriction |

**Estimate: ~250–350 lines.** Days for someone fluent in MCSCF gradient theory; 1–2 weeks
otherwise, nearly all of it spent on §6.

---

## 9. Validation

**Build the finite-difference harness first and validate it on the restricted path**, where
PySCF is long-established. Two failure modes cost three attempts during scoping:

* **Units.** Geometry strings are Ångström by default; gradients come back in **Ha/Bohr**.
  Divide analytic values by `0.52917721092` before comparing. An unconverted comparison looks
  like a ~1.9× discrepancy, which reads like a spin-factor bug and is not one.
* **Active-space reordering across displaced geometries** makes the differentiated function
  discontinuous. Symptom: an FD value that fails to settle as $h$ shrinks.

Reference numbers already measured, OH/STO-3G CAS(3,(2,1)), `grad/ucasci.py` against central
differences on the bond length — this validates the harness, and independently confirms the
*UCASCI* path is correct:

| $h$ | FD | analytic | diff |
|---|---|---|---|
| 2e-3 | −0.079428481 | −0.079418995 | 9.49e-06 |
| 1e-3 | −0.079421531 | −0.079418995 | **2.54e-06** |

Converging as $h^2$, as central differences should.

**Test matrix for the new code:**

1. **Closed-shell reduction.** `UCASSCF` on a singlet with $n_c^\alpha = n_c^\beta$ must
   reproduce `CASSCF`'s gradient to machine precision. Catches every factor-of-2 and
   $\alpha\beta$-symmetry error in §6 at once.
2. **Finite differences** on 2–3 genuinely unrestricted systems (OH doublet, O₂ triplet).
3. **$n_c^\alpha \neq n_c^\beta$**, which PySCF allows and which the repo already gates on the
   energy path (`UnrestrictedActiveSpaceEdges`).
4. **Stationarity guard** — assert $\lVert g^\sigma\rVert$ is small before trusting the number,
   per §5.
5. **`internal_rotation = True`** once `uniq_var_indices` exists: the gradient must improve
   against FD at a truncated $M$, and be unchanged at the exact ceiling.

---

## 10. Guards to carry over

`grad/ucasci.py:24-35` is the precedent — raise rather than return a wrong number:

* **Density-fitted UHF orbitals** — needs DF-UHF orbital-response terms.
* **KS orbitals** — needs the UKS/CPKS response; `grad/ukscasci.py` is the analogue.
* **`mc.frozen is not None`** — the restricted code raises; keep it.
* **Unconverged CASSCF** — §0 fails silently. Measured on the restricted path:
  $\lVert g\rVert = 1.7\times10^{-3}$ after 12 macroiterations on N₂/STO-3G CAS(4,4) versus
  $3\times10^{-6}$ on N₂/cc-pVDZ. A gradient taken at the former is wrong at roughly that scale.

---

## 11. Where it should live

Upstream PySCF is the right home — this is a PySCF gap, not a `gpu-dmrg` defect, and every
equation above is solver-agnostic.

If implemented in this repo instead, it must **not** be installed on the mcscf object:
`nuc_grad_method` is in the `STOCK` tuple in
[`tests/python/test_contract.py`](tests/python/test_contract.py), so shadowing it breaks the
"stock PySCF object, `fcisolver` swapped" property that test exists to protect. It would have to
be an explicit opt-in helper — the pattern `gpu_dmrg_scf.spin_square(mc)` already established for
"PySCF cannot do this, here is a function that can".

## References

* Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure Theory*, ch. 10 (MCSCF gradients,
  generalized Fock, the Pulay term).
* *J. Comput. Chem.* **5**, 589 — the reference cited by `pyscf/grad/casscf.py` itself.
* `pyscf/grad/casscf.py` — the structural template.
* `pyscf/grad/uhf.py` — the unrestricted derivative-integral and J/K infrastructure to build on.
