# PySCF interface for gpu-dmrg — implementation plan

Goal: run **standard `mcscf.CASCI` / `CASSCF` and `mcscf.UCASCI` / `UCASSCF`** against the `qops`
GPU DMRG engine by swapping the FCI solver, exactly as
[pyscf/dmrgscf](https://github.com/pyscf/dmrgscf) does for Block/StackBlock.

The engine is **SZ, never S²-adapted** — it works in `(N, 2Sz)` sectors regardless of the reference.
That is orthogonal to which integrals it is fed: RHF-like (one spatial set) and UHF (separate α/β
sets) are both supported, by two different constructors. So a *restricted* CASSCF is not "the
spin-adapted case" here — it is the same SZ solve with one set of integrals.

```python
from pyscf import gto, scf, mcscf
from gpu_dmrg_scf import DMRGCI, DMRGSCF, DMRGCASCI

mf = scf.RHF(mol).run()

# (a) the dmrgscf-native way — plain pyscf objects, solver swapped
mc = mcscf.CASCI(mf, 30, 30)
mc.fcisolver = DMRGCI(mol, max_bond=2000, e_conv=1e-7)
mc.kernel()

# (b) shortcuts
mc = DMRGCASCI(mf, 30, 30, max_bond=2000)     # CASCI  + DMRG solver
mc = DMRGSCF(mf, 30, 30, max_bond=2000)       # CASSCF + DMRG solver
mc.kernel()

# --- unrestricted: same solver class, it dispatches on the tuple integrals ---
umf = scf.UHF(mol).run()
mc = mcscf.UCASSCF(umf, 15, (11, 10))
mc.fcisolver = DMRGCI(mol, max_bond=1000)
mc.kernel()
```

### Scope decisions (2026-08-03)

- **No MPS restart.** Each `kernel()` call is a fresh DMRG run, as dmrgscf behaves with
  `restart=False`. This removes the need for C++ MPS save/load and for a long-lived worker process.
  Consequence: the energy **and** the RDMs must be produced in the *same* subprocess invocation,
  because the MPS dies with the process — see point 12.
- **Single root only.** No state-average, no state-specific, no excited states. `nroots > 1` and the
  `mcscf.addons` state-average wrappers raise `NotImplementedError`.
- **Unrestricted is core scope, not an extra.** `UCASCI` / `UCASSCF` from the start, via the
  engine's native UHF constructor. One solver class covers both restricted and unrestricted — it
  dispatches on whether PySCF hands it tuple integrals. **The unrestricted fcisolver contract is
  not the same as the restricted one** — section 2.6.

---

## 1. Architecture

Two backends behind one solver class. Same `DMRGCI` API, same artifacts, same conventions.

| backend | what happens | when to use |
|---|---|---|
| `"subprocess"` (default) | writes `integrals.npz` + `qops.json`, runs `mpiprefix container python -m gpu_dmrg_scf.server <rundir>`, reads `result.npz` | multi-rank / multi-GPU; PySCF stays a single process |
| `"inproc"` | imports `_dmrg_qops` in-process, no file I/O | single GPU, dev/debug, when PySCF already runs inside the job |
| `"fcistub"` | same file protocol, but the child answers from `pyscf.fci` | **testing with no GPU and no C++ build** (point 17) |

Why `subprocess` is the default rather than in-process: under `srun -n 4` an in-process solver
means four redundant copies of the RHF/CASSCF orbital optimization. dmrgscf's model — one PySCF
process, `mpiprefix` fans out only the solver — is the right one.

### Run-directory artifacts

Mirrors dmrgscf's `FCIDUMP` / `dmrg.conf` / `dmrg.out` / `dmrg.e` split, with npz instead of text:

```
runtime_dir/
  integrals.npz   # h1e, g2e, ecore, norb, n_elec, two_sz   (or the 5 UHF blocks)
  qops.json       # engine config: gpu, ooc, n_threads, profiling, tuning{}, max_bond, n_sweeps, …
  result.npz      # energy, dw, sweeps_done, converged, s2, dm1a/dm1b, dm2aa/dm2ab/dm2bb
  dmrg.out        # child stdout+stderr; tail -100 dumped on failure
```

Overwritten each macroiteration (dmrgscf does the same). `keep_runs=True` archives them per
iteration for debugging.

---

## 2. The fcisolver contract — what PySCF actually touches

Verified by reading every `fcisolver.` access in `pyscf/mcscf/casci.py`, `mc1step.py` and
`addons.py` (line numbers are from pyscf master). PySCF has no fcisolver ABC — the contract is
duck-typed, and most of it is `getattr`-guarded, so the required set is small.

`mc.nelecas` is **always a tuple `(na, nb)`** when the call comes from CASCI/CASSCF; accept an int
too for direct calls.

### 2.1 Required for `mcscf.CASCI`

| member | signature / type | called from |
|---|---|---|
| `kernel` | `(h1e, eri, norb, nelec, ci0=None, ecore=0, **kwargs)` → `(e_tot, civec)` | casci.py:609 |
| `make_rdm1` | `(civec, ncas, nelec)` → spin-traced `dm1` | casci.py:238, 285, 482, 493, 1067 |
| `make_rdm1s` | `(civec, ncas, nelec)` → `(dm1a, dm1b)` | casci.py:98, 1049 |
| `dump_flags` | `(verbose=None)` | casci.py:855, mc1step.py:828 |
| `mol` | attribute — PySCF **writes** it | casci.py:887 (`reset()`) |
| `orbsym` | attribute — PySCF **writes** it when `mol.symmetry` | casci.py:385 |

Three details in the `kernel` call that are easy to get wrong:

```python
# casci.py:609 — the actual call
e_tot, fcivec = casci.fcisolver.kernel(h1eff, eri_cas, ncas, nelecas,
                                       ci0=ci0, verbose=log,          # <- a Logger object
                                       max_memory=max_memory,
                                       ecore=energy_core)
```
- `verbose=` is a **Logger instance**, not an int, and `max_memory`/`tol`/`max_cycle` also arrive as
  kwargs → `**kwargs` must swallow them.
- `eri` is **4-fold packed** `(npair, npair)` from `get_h2eff()` → `ao2mo.restore(1, eri, norb)`.
- The returned energy must **include `ecore`** — CASCI derives `e_cas = e_tot - energy_core`.
- The returned `civec` is an opaque token for an external solver (dmrgscf returns `0`). PySCF stores
  it in `mc.ci` and hands it straight back as the first argument of every `make_rdm*` call.

### 2.2 Additionally required for `mcscf.CASSCF`

| member | signature | called from |
|---|---|---|
| `make_rdm12` | `(civec, ncas, nelec)` → `(casdm1, casdm2)` spin-traced | mc1step.py:95, 377, 458, 1092, 1164 |
| `approx_kernel` | `(h1e, eri, norb, nelec, ci0=None, ecore=0, tol=None, max_memory=None, **kwargs)` → `(e, civec)` | mc1step.py:1106 |

`make_rdm12` is the hot path — every macro- **and** micro-iteration needs it.

**`approx_kernel` is load-bearing, not an optimization.** Its mere presence short-circuits
`solve_approx_ci` (mc1step.py:1096) before PySCF tries to do dense CI algebra:

```python
if getattr(self.fcisolver, 'approx_kernel', None):        # <-- we take this branch
    e, ci1 = fn(h1, h2, ncas, nelecas, ecore=ecore, ci0=ci0, tol=tol, max_memory=...)
    return ci1, None                                     # g = None
elif not (getattr(self.fcisolver, 'contract_2e', None) and
          getattr(self.fcisolver, 'absorb_h1e', None)):
    e, ci1 = self.fcisolver.kernel(..., max_cycle=self.ci_response_space)
    return ci1, None
h2eff = self.fcisolver.absorb_h1e(h1, h2, ncas, nelecas, .5)   # dense CI vectors —
hc = self.fcisolver.contract_2e(h2eff, ci0, ncas, nelecas)     # impossible for an MPS
... self.fcisolver.pspace_size ... self.fcisolver.conv_tol
```

Returning `g = None` matters a second time at mc1step.py:1084, which skips the CI trust-region
vector arithmetic — the comment there reads literally
`# So state average CI, DMRG etc will not be applied`. And note the second return value flows
directly into `make_rdm12(ci1, ...)` at mc1step.py:1092, so whatever token `approx_kernel` returns
must be acceptable as the `state` argument of the RDM methods.

### 2.3 Optional — present means used, absent means gracefully skipped

| member | how it is guarded | consequence if absent | plan |
|---|---|---|---|
| `spin_square(civec, ncas, nelec)` → `(ss, mult)` | `getattr` + `except NotImplementedError` (casci.py:955, mc1step.py:905) | S² simply not printed | **implement** — real measurement (point 9) |
| `converged` (bool **attribute**) | `getattr(...) is not None` → `self.converged = np.all(...)` (casci.py:1172) | CASCI always claims convergence | **implement**, but see the trap below |
| `make_rdm12s` / `make_rdm1s` | direct, by UCASSCF and `analyze()` | — | implement |
| `nroots` | `addons.py:873, 1132` (state-average/-specific only) | — | keep `= 1`, raise if set higher |
| `large_ci`, `states_large_ci` | `getattr` (casci.py:146) | `analyze()` skips "Largest CI components" | omit |
| `transform_ci_for_orbital_rotation` | `getattr` (casci.py:346) | `canonicalize` / `cas_natorb_()` logs *"FCI vector not available"* and **re-runs CASCI** — a whole extra DMRG run | omit; document the cost |
| `absorb_h1e`, `contract_2e`, `pspace_size`, `conv_tol` | only reached when `approx_kernel` is absent | — | **deliberately omit** (see 2.2) |
| `trans_rdm1`, `trans_rdm12`, `make_rdm123` | `mrpt`/NEVPT2 only | — | omit → `NotImplementedError` |
| `states_*` | state-average addons | — | omit |

**The `converged` trap:** qops' `converged()` returns `False` whenever `e_conv` was off
([docs/api.md](docs/api.md#L89)), because it means "met its `e_conv` criterion". Exposing that
verbatim makes CASCI report a false "not converged". Set the attribute to `True` when
`e_conv <= 0`, and only mirror the engine value when a criterion was actually requested.

### 2.4 Attributes PySCF *writes* onto the solver

`orbsym` (casci.py:385), `mol` (casci.py:887), plus `lindep` / `max_cycle` / `conv_tol` in
`CASCI.__init__` and `CASSCF.__init__` (casci.py:802-806, mc1step.py:770-772 — those land on the
*default* solver and are lost when we replace it, so they only matter if someone assigns our solver
before construction finishes). Because `lib.StreamObject.check_sanity` warns about attributes
outside `_keys`, **every one of these must be initialized in `__init__` before `self._keys` is
frozen**.

### 2.5 Minimum viable set (restricted)

Nine members get a working DMRG-CASSCF: `kernel`, `approx_kernel`, `make_rdm12`, `make_rdm1`,
`make_rdm1s`, `dump_flags`, and the attributes `mol`, `orbsym`, `nroots` (+ `converged` and
`spin_square` for correct reporting). Everything else in `DMRGCI` is ergonomics or a guard rail.

### 2.6 Unrestricted — `mcscf.UCASCI` / `UCASSCF` differ in four ways

From `pyscf/mcscf/ucasci.py` and `umc1step.py`. These are not cosmetic: three of the four would be
silent bugs or crashes if the restricted assumptions were carried over.

**(a) The integrals arrive as tuples, and the ERIs are *already dense*.** `ucasci.get_h2eff`
(ucasci.py:396) transforms over `hstack((Ca, Cb))`, calls `ao2mo.restore(1, ...)`, and slices:

```python
eri_aa = eri[:na,:na,:na,:na];  eri_ab = eri[:na,:na,na:,na:];  eri_bb = eri[na:,na:,na:,na:]
```

So `h1e = (h1e_a, h1e_b)` and `eri = (eri_aa, eri_ab, eri_bb)` in **dense norb⁴ chemist form** —
the `ao2mo.restore(1, ...)` that the restricted path needs must **not** be applied here. And
`eri_ab` is already "electron 1 = α, electron 2 = β", matching the engine's `g2e_ab`
([docs/api.md](docs/api.md#L50)) with no transposition. Dispatch on `isinstance(h1e, tuple)`.

**(b) `make_rdm12s`, not `make_rdm12`.** UCASSCF uses it exclusively (umc1step.py:262, 318, 628);
the spin-traced `make_rdm12` is never called. Return `((dm1a, dm1b), (dm2aa, dm2ab, dm2bb))` —
umc1step.py:319 indexes `casdm1[0]` / `casdm1[1]` for its `norm_ddm`, so it must be a 2-tuple of
arrays, not a stacked array. This maps 1:1 onto `make_rdm1()` + `make_rdm2()`, so the unrestricted
path needs **no spin tracing at all** — strictly simpler than the restricted one.

**(c) `approx_kernel` is mandatory, and called with a shorter signature.** `umc1step.solve_approx_ci`
(umc1step.py:694) has **no `elif not (contract_2e and absorb_h1e)` fallback** — unlike its
restricted twin. Without `approx_kernel` it goes straight into dense CI algebra:

```python
if getattr(self.fcisolver, 'approx_kernel', None):
    ci1 = self.fcisolver.approx_kernel(h1, h2, ncas, nelecas, ci0=ci0)[1]   # no ecore/tol/max_memory!
    return ci1, None
h2eff = self.fcisolver.absorb_h1e(h1, h2, ncas, nelecas, .5)   # <- otherwise straight here
```

Two consequences: `ecore`, `tol` and `max_memory` must all be **optional with working defaults**
(`ecore=0` here, so the returned energy is meaningless — PySCF takes only `[1]` and discards it);
and the honoring-`tol` refinement in point 7 simply won't fire on the unrestricted path.

**(d) `spin_square` is used as a *gate*, not called.** ucasci.py:235 checks
`getattr(self.fcisolver, 'spin_square', None)` for truthiness and then calls PySCF's own

```python
ss = fci.spin_op.spin_square(self.ci, ncas, nelecas, mocas, ovlp_ao, self.fcisolver)
```

which internally does `fcisolver.make_rdm12s(...)` → `spin_square_general(dm1a, dm1b, dm2aa, dm2ab,
dm2bb, mo_coeff, ovlp)` (spin_op.py:121-124). So on the unrestricted path PySCF builds the α/β MO
overlap and computes the **physical** ⟨S²⟩ itself, from our RDMs — we get it for free and must
**not** pass `ab_ovlp` there. That is the same quantity `measure_s2(ab_ovlp=W)` computes internally
(docs/api.md calls it a `spin_square_general` port), which makes it a free cross-check between the
two implementations. Our `spin_square` must merely *exist* for the branch to be taken.

Beyond that, `make_rdm1s` (ucasci.py:298, 377) and `dump_flags` (ucasci.py:195) are needed as in the
restricted case; `orbsym` is never written by `ucasci.py` (no symmetry handling there).

**Unrestricted minimum viable set:** `kernel`, `approx_kernel`, `make_rdm12s`, `make_rdm1s`,
`spin_square` (existence), `dump_flags`, + `mol`, `nroots`, `converged`.

---

## 3. File layout

```
python/gpu_dmrg_scf/
  __init__.py           # exports DMRGCI, DMRGSCF, DMRGCASCI, settings
  settings.py.example   # machine-level config, mirrors dmrgscf/settings.py
  dmrgci.py             # the solver class + shortcuts — PURE python, never imports _dmrg_qops
  protocol.py           # the npz/json encoding; the ONLY place both sides agree on names
  server.py             # child entry point: python -m gpu_dmrg_scf.server <rundir>
  _fcistub.py           # test backend: pyscf.fci behind the same protocol
tests/python/
  test_protocol.py         # round-trip
  test_conventions.py      # RDM conventions + energy reconstruction vs pyscf FCI
  test_casci.py            # CASCI(H6) vs exact
  test_casscf.py           # CASSCF(H6) vs pyscf CASSCF
  test_ucasci.py           # UCASCI(N3 doublet) + <S^2> cross-check
  test_ucasscf.py          # UCASSCF(N3 doublet) vs pyscf UCASSCF
examples/scf/
  casci_n2.py
  casscf_benzene_cas3030.py
```

`dmrgci.py` importing nothing from `_dmrg_qops` is deliberate: the whole parent side stays
testable on a laptop with no GPU and no build.

---

## 4. Implementation points

### Phase 0 — local dev environment

1. **Create a venv with the Python deps.** Currently `python3` (3.14, homebrew) has no numpy,
   pyscf or nanobind; `ninja` is missing; `build/` holds a stale empty CMake cache.
   ```bash
   uv venv --python 3.12 .venv && . .venv/bin/activate
   uv pip install numpy scipy pyscf nanobind pytest
   brew install ninja
   ```
2. **CPU-only build green.** `rm -rf build` first — the cached `CMAKE_MAKE_PROGRAM-NOTFOUND`
   will otherwise persist.
   ```bash
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF
   cmake --build build -j && ctest --test-dir build
   ```
   The CPU block-sparse executor is the correctness oracle (README), so this is enough to gate
   everything except device kernels.

### Phase 1 — configuration and the wire protocol

3. **`settings.py` convention** (mirror dmrgscf: a module that raises a clear `ImportError` with
   the path to create, plus a `pyscf.__config__` fallback).
   ```python
   # settings.py.example
   QOPS_PYTHON     = 'python'                         # interpreter that can import _dmrg_qops
   QOPS_MODULEPATH = '/path/to/gpu-dmrg/build'        # prepended to PYTHONPATH for the child
   QOPS_CONTAINER  = ''                               # e.g. 'singularity exec --nv /path/dmrg_qops.sif'
   QOPS_SCRATCHDIR = os.path.join(lib.param.TMPDIR, str(os.getpid()))   # engine OOC scratch
   QOPS_RUNTIMEDIR = str(os.getpid())                 # where the npz/json artifacts go
   MPIPREFIX       = ''                               # '' | 'mpirun -n 4' | 'srun --mpi=pmix -n 8'
   ```
4. **`protocol.py`** — one function pair per artifact so the two sides cannot drift. Version every
   payload with a `format` key and reject mismatches loudly.
   ```python
   FORMAT = 1
   INTEGRALS, CONFIG, RESULT, OUTPUT = "integrals.npz", "qops.json", "result.npz", "dmrg.out"

   def write_integrals(rundir, h1e, g2e, ecore, n_elec, two_sz):
       """RHF: h1e (norb,norb), g2e (norb,)*4 chemist. UHF: pass tuples -> 5 blocks."""
       if isinstance(h1e, tuple):
           ha, hb = h1e; gaa, gab, gbb = g2e
           np.savez(os.path.join(rundir, INTEGRALS), format=FORMAT, uhf=True,
                    h1e_a=ha, h1e_b=hb, g2e_aa=gaa, g2e_ab=gab, g2e_bb=gbb,
                    ecore=ecore, n_elec=n_elec, two_sz=two_sz)
       else:
           np.savez(os.path.join(rundir, INTEGRALS), format=FORMAT, uhf=False,
                    h1e=h1e, g2e=g2e, ecore=ecore, n_elec=n_elec, two_sz=two_sz)

   def read_integrals(rundir):  -> dict          # asserts format == FORMAT
   def write_config(rundir, cfg: dict)           # json.dump, sorted keys (diffable)
   def read_config(rundir)   -> dict
   def write_result(rundir, **kw)                # np.savez; RDMs optional
   def read_result(rundir)   -> dict
   ```
   Arrays must be written `np.ascontiguousarray(..., dtype=float)` — the nanobind signatures take
   dense C-contiguous doubles.

### Phase 2 — the solver class (parent side)

5. **`DMRGCI(lib.StreamObject)` skeleton.** Attribute names track dmrgscf where a counterpart
   exists, and the engine's own vocabulary where it does not.
   ```python
   class DMRGCI(lib.StreamObject):
       def __init__(self, mol=None, max_bond=1000, e_conv=1e-7, n_sweeps=8, n_threads=None):
           self.mol, self.stdout, self.verbose = mol, ..., ...
           # --- run parameters (dmrgscf: maxM / tol / maxIter) ---
           self.max_bond      = max_bond
           self.e_conv        = e_conv
           self.n_sweeps      = n_sweeps          # MAXIMUM; e_conv stops early
           self.warmup_bond   = 0                 # 0 = max_bond
           self.approx_n_sweeps = 4               # used by approx_kernel
           self.approx_e_conv   = 1e-5
           # --- engine gates (docs/api.md) ---
           self.gpu, self.ooc, self.profiling = None, None, 1
           self.tuning        = {}                # passed straight through
           # --- execution (dmrgscf: executable / mpiprefix / scratchDirectory / runtimeDir) ---
           self.backend       = 'subprocess'
           self.executable    = settings.QOPS_PYTHON
           self.container     = settings.QOPS_CONTAINER
           self.module_path   = settings.QOPS_MODULEPATH
           self.mpiprefix     = settings.MPIPREFIX
           self.scratch_dir   = settings.QOPS_SCRATCHDIR
           self.runtime_dir   = settings.QOPS_RUNTIMEDIR
           self.output_file   = protocol.OUTPUT
           # --- pyscf fcisolver contract (section 2) ---
           self.nroots        = 1
           self.spin          = mol.spin if mol is not None else 0     # 2*Sz
           self.orbsym, self.wfnsym, self.groupname = [], None, None   # PySCF WRITES orbsym
           self.converged     = True     # see the trap in 2.3 — not the engine value verbatim
           self.conv_tol, self.max_cycle, self.lindep = 1e-7, 50, 1e-14   # written by CASCI.__init__
           # --- what to measure alongside the energy (see point 12) ---
           self.want_rdm1, self.want_rdm2, self.want_s2 = True, True, True
           self.keep_runs = False
           self._rdm_cache, self._last, self._iter = None, None, 0
           self._keys = set(self.__dict__.keys())
   ```
6. **`kernel()` — the one method PySCF actually calls.** One body serves restricted and
   unrestricted; the *only* branch is how the integrals are normalized (2.6a).
   ```python
   def kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0, **kwargs):
       na, nb = _normalize_nelec(nelec, self.spin)     # int -> (na, nb) using 2Sz = self.spin
       self.spin = na - nb
       if self.nroots != 1:
           raise NotImplementedError("qops is a single-root engine; nroots > 1 unsupported")
       if kwargs.get('orbsym') or self.groupname:
           logger.warn(self, "point-group symmetry is ignored: the qops engine has no irrep gate")

       h, g = _normalize_integrals(h1e, eri, norb)     # -> arrays, or 2-/3-tuples for UHF
       res = self._run(h, g, float(ecore), na + nb, na - nb,
                       max_bond=self.max_bond, n_sweeps=self.n_sweeps,
                       warmup_bond=self.warmup_bond, e_conv=self.e_conv)
       self._cache_rdms(res, norb)
       self._last = res
       self.converged = bool(res['converged']) if self.e_conv > 0 else True   # 2.3
       logger.info(self, "DMRG E = %.10f  dw = %.3e  sweeps = %d  converged = %s",
                   res['energy'], res['dw'], res['sweeps_done'], bool(res['converged']))
       return res['energy'], 0        # dmrgscf also returns a state tag, not a CI vector

   def _normalize_integrals(h1e, eri, norb):
       """CASCI/CASSCF hand 4-fold-packed ERIs; UCASCI/UCASSCF hand DENSE tuples (2.6a)."""
       if isinstance(h1e, (tuple, list)):                  # unrestricted
           assert len(h1e) == 2 and len(eri) == 3, "expected (ha,hb) and (aa,ab,bb)"
           return tuple(_c(x) for x in h1e), tuple(_c(x) for x in eri)   # already norb^4
       return _c(h1e), _c(ao2mo.restore(1, np.asarray(eri), norb))       # restricted: unpack
   # _c = np.ascontiguousarray(..., dtype=float) — the nanobind signatures want dense C doubles
   ```
   `ci0` is accepted and ignored (no restart). Return value `0` is the "civec" PySCF stores in
   `mc.ci` and hands back to `make_rdm*` as `state`. Applying `restore(1)` to the unrestricted
   tuples, or forgetting it in the restricted case, are the two most likely first bugs — hence the
   assert and the dedicated test in point 19.
7. **`approx_kernel()`** — dmrgscf uses restart + `approx_maxIter`; without restart the honest
   analogue is *fewer sweeps and a looser tolerance*:
   ```python
   def approx_kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0,
                     tol=None, max_memory=None, **kwargs):
       e_conv = max(self.approx_e_conv, tol) if tol else self.approx_e_conv
       with _override(self, n_sweeps=self.approx_n_sweeps, e_conv=e_conv):
           return self.kernel(h1e, eri, norb, nelec, ci0, ecore, **kwargs)
   ```
   Restricted CASSCF passes `tol = max(self.conv_tol, norm_gorb**2 * .1)` (mc1step.py:1102) —
   honoring it means loose micro-iterations early and tight ones near convergence, for free.
   **Every keyword must stay optional**: `UCASSCF` calls this as
   `approx_kernel(h1, h2, ncas, nelecas, ci0=ci0)[1]` with **no `ecore`, no `tol`, no
   `max_memory`** (2.6c), so the `tol` refinement silently doesn't apply there and `ecore` defaults
   to 0 (the energy is discarded — only `[1]` is read). **This method must exist**, and for
   `UCASSCF` there is no fallback at all if it doesn't — see 2.2 and 2.6c. Optionally cheapen the
   early sweeps further via `tuning={'dav_rtol_warm': 1e-4, 'dav_warm_sweeps': 2}` (docs/api.md).
8. **RDM family — served from the cache written by `kernel()`.** The engine's conventions already
   match PySCF's, so no reconstruction tricks (this is where dmrgscf is at its most fragile).
   ```python
   def make_rdm1s(self, state, norb, nelec, **kwargs):
       dm1a, dm1b = self._rdms('dm1a', 'dm1b')          # direct from make_rdm1()
       return dm1a, dm1b

   def make_rdm1(self, state, norb, nelec, **kwargs):
       dm1a, dm1b = self.make_rdm1s(state, norb, nelec)
       return dm1a + dm1b

   def make_rdm12s(self, state, norb, nelec, **kwargs):
       return self._rdms('dm1a','dm1b'), self._rdms('dm2aa','dm2ab','dm2bb')

   def make_rdm12(self, state, norb, nelec, **kwargs):
       (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = self.make_rdm12s(state, norb, nelec)
       dm2 = dm2aa + dm2bb + dm2ab + dm2ab.transpose(2, 3, 0, 1)   # dm2ba = dm2ab^T
       return dm1a + dm1b, dm2
   ```
   `dm2ba[p,q,r,s] = <a†_pβ a†_rα a_sα a_qβ> = dm2ab[r,s,p,q]` — hence the transpose. This is the
   spin trace `mcscf.CASSCF` consumes for its gradient. **`UCASSCF` never calls `make_rdm12`** — it
   uses `make_rdm12s` exclusively (2.6b), which is the raw engine output, so the unrestricted path
   does no spin tracing and cannot get this transpose wrong. Keep the 2-tuple/3-tuple shapes:
   umc1step.py:319 indexes `casdm1[0]`/`casdm1[1]`.
9. **`spin_square()` is a real measurement, not a stub.** dmrgscf returns the exact `S(S+1)`
   because Block is SU(2)-adapted; qops is SZ, so ⟨S²⟩ is a genuine spin-contamination diagnostic.
   ```python
   def spin_square(self, civec, norb, nelec):
       ss = self._last['s2']                 # measure_s2() in the child
       s  = 0.5 * (np.sqrt(1 + 4 * ss) - 1)  # solve S(S+1) = <S^2>
       return ss, 2 * s + 1
   ```
   Which value is correct depends on the path, and the two are *not* interchangeable:
   - **`CASCI` / `CASSCF`** call this method and print `ss[0]`. One spatial orbital set, so the
     cheap same-spatial-basis `measure_s2()` is already the physical value.
   - **`UCASCI`** does **not** call it — it only checks that the attribute exists, then computes
     ⟨S²⟩ itself from `make_rdm12s` with the α/β MO overlap (2.6d). Nothing to wire up; do **not**
     pass `ab_ovlp` on that path, PySCF has already accounted for it.
   - **Direct use with UHF orbitals** (no `UCASCI` wrapper) is the only case needing the
     `ab_ovlp = Ca.T @ S_AO @ Cb` attribute forwarded to `measure_s2(ab_ovlp=W)`, since the
     same-spatial-basis convention is not physical when Cα ≠ Cβ.

   Because 2.6d routes ⟨S²⟩ through `spin_square_general` on PySCF's side while `measure_s2(ab_ovlp)`
   is a port of that same function on the engine's side, comparing them on one UHF case is a free
   cross-validation of both — worth an explicit test (point 20).
10. **Handle the unsupported surface in two different ways — the distinction matters.**
    - *Raise* `NotImplementedError` where PySCF never probes with `getattr`, or where it catches it:
      `nroots > 1`, `weights`, `mcscf.state_average_`, `trans_rdm1/12`, `make_rdm123/rdm3/rdm4`,
      `nevpt_intermediate` (→ no `mrpt.NEVPT`). `spin_square` is safe to raise from too — PySCF
      wraps it in `except NotImplementedError`.
    - *Omit entirely*, never stub, everything PySCF probes with `getattr` (2.3):
      `transform_ci_for_orbital_rotation`, `large_ci`, `states_*`, and above all
      `absorb_h1e` / `contract_2e` / `pspace_size`. A stub that raises would pass the truthiness
      guard and then crash uncaught; their **absence** is what routes CASSCF away from dense CI
      algebra and lets `canonicalize` fall back to re-running CASCI.
11. **Housekeeping:** `dump_flags()` (log every knob, as dmrgscf does — it is the single best
    debugging aid), `dryrun(mc)` that writes `integrals.npz` + `qops.json` and stops, and
    `cleanup()` removing the scratch/run dirs.

### Phase 3 — the child process

12. **`server.py`** — the whole run in one invocation, because the MPS does not outlive it.
    ```python
    def main(rundir):
        cfg, ints = protocol.read_config(rundir), protocol.read_integrals(rundir)
        comm, rank = _mpi_comm(), 0
        if comm is not None: rank = comm.Get_rank()

        import _dmrg_qops as q
        args = ((ints['h1e_a'], ints['h1e_b'], ints['g2e_aa'], ints['g2e_ab'], ints['g2e_bb'])
                if ints['uhf'] else (ints['h1e'], ints['g2e']))
        drv = q.Dmrg(*args, ints['ecore'], int(ints['n_elec']), int(ints['two_sz']),
                     gpu=cfg['gpu'], ooc=cfg['ooc'], n_threads=cfg['n_threads'],
                     profiling=cfg['profiling'], gpu_device=_local_rank(),
                     scratch_dir=cfg['scratch_dir'], tuning=cfg['tuning'], comm=comm)

        e, dw = drv.compute(cfg['max_bond'], cfg['n_sweeps'],
                            warmup_bond=cfg['warmup_bond'], e_conv=cfg['e_conv'])
        out = dict(energy=e, dw=dw, sweeps_done=drv.sweeps_done(), converged=drv.converged())
        if cfg['want_s2']:   out['s2'] = drv.measure_s2()          # COLLECTIVE — all ranks
        if cfg['want_rdm2']:                                        # COLLECTIVE — all ranks
            out['dm1a'], out['dm1b'] = drv.make_rdm1()
            out['dm2aa'], out['dm2ab'], out['dm2bb'] = drv.make_rdm2()
        elif cfg['want_rdm1']:
            out['dm1a'], out['dm1b'] = drv.make_rdm1()
        if rank == 0: protocol.write_result(rundir, **out)           # rank 0 writes ONLY
        drv.cleanup()
    ```
    Three rules that are easy to get wrong: **every session method is MPI-collective** so all ranks
    must call them in the same order (docs/api.md); **only rank 0 writes** `result.npz`; and any
    exception must print a traceback and `sys.exit(1)` so the parent's `check_call` raises.
13. **`gpu_device` = local rank**, one GPU per rank: read `OMPI_COMM_WORLD_LOCAL_RANK`, then
    `SLURM_LOCALID`, then `MV2_COMM_WORLD_LOCAL_RANK`; default `-1`.
14. **Launch, dmrgscf-style** (`executeBLOCK`, dmrgci.py:943 — keep the `tail -100` behaviour):
    ```python
    cmd = ' '.join(filter(None, [self.mpiprefix, self.container, self.executable,
                                 '-u', '-m', 'gpu_dmrg_scf.server', rundir]))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([self.module_path, pkg_root,
                                                       os.environ.get('PYTHONPATH', '')]))
    with open(outfile, 'w') as fh:
        check_call(cmd, shell=True, cwd=self.runtime_dir, stdout=fh, stderr=STDOUT, env=env)
    # on CalledProcessError: log cmd, dump tail -100 of outfile, re-raise
    ```

### Phase 4 — shortcuts

15. **`DMRGSCF(mf, norb, nelec, max_bond=1000, e_conv=1e-7, **kwargs)`** — dispatch on the mean
    field so one entry point covers both spin cases:
    ```python
    if isinstance(mf, scf.uhf.UHF):        mc = mcscf.UCASSCF(mf, norb, nelec, **kwargs)
    elif getattr(mf, 'with_df', None):     mc = mcscf.DFCASSCF(mf, norb, nelec, **kwargs)
    else:                                  mc = mcscf.CASSCF(mf, norb, nelec, **kwargs)
    mc.fcisolver = DMRGCI(mf.mol, max_bond=max_bond, e_conv=e_conv)
    ```
    Then move `mc.chkfile` off the SCF chkfile as dmrgscf does. Do **not** install dmrgscf's
    `restart_scheduler_` callback (no restart). Note in the docstring that DMRG-CASSCF usually wants
    `mc.internal_rotation = True` when the active space is not fully optimized. Check the UHF branch
    first — `mcscf.DFCASSCF` would otherwise swallow a density-fitted UHF reference.
16. **`DMRGCASCI(mf, norb, nelec, ...)`** — same dispatch for `mcscf.CASCI` / `mcscf.UCASCI`.
    *Naming caveat:* in dmrgscf `DMRGCI` is the **solver class** and `DMRGSCF` the shortcut
    *function*. Keeping `DMRGCI` as the class (for drop-in familiarity) means the CASCI shortcut
    needs a different name — hence `DMRGCASCI`. No separate `UDMRGSCF` is needed: the shortcuts
    dispatch, and the solver class is spin-agnostic (2.6a).

### Phase 5 — tests that need no GPU

17. **`_fcistub.py`: the highest-value item in this plan.** A child that reads the same
    `integrals.npz`, solves with `pyscf.fci.direct_uhf`, and writes the same `result.npz`. It gates
    the protocol, every RDM convention, and full CASSCF convergence **with no GPU and no C++
    build** — i.e. everything reachable from this laptop.
18. `test_protocol.py` — RHF and UHF round-trip; format-mismatch rejection.
    Plus a **contract test** asserting section 2 mechanically, so a refactor cannot silently break
    the duck typing:
    ```python
    REQUIRED = ['kernel', 'approx_kernel', 'make_rdm12', 'make_rdm12s',   # rdm12s: UCASSCF (2.6b)
                'make_rdm1', 'make_rdm1s', 'spin_square', 'dump_flags']
    FORBIDDEN = ['absorb_h1e', 'contract_2e', 'pspace_size',      # would route CASSCF into dense CI
                 'transform_ci_for_orbital_rotation', 'large_ci']  # getattr-guarded: stub == crash
    ATTRS = ['mol', 'orbsym', 'nroots', 'converged', 'spin']
    s = DMRGCI(mol)
    assert all(callable(getattr(s, m, None)) for m in REQUIRED)
    assert not any(getattr(s, m, None) for m in FORBIDDEN)
    assert all(hasattr(s, a) for a in ATTRS)      # must predate the _keys freeze
    # UCASSCF calls approx_kernel with NO ecore/tol/max_memory (2.6c) — assert it survives that
    inspect.signature(s.approx_kernel).bind(h1e, eri, norb, nelec, ci0=None)
    ```
19. `test_conventions.py` — against `pyscf.fci` on H4/H6 STO-3G: `trace(dm1) == nelec`;
    `dm1a/dm1b` element-wise; the spin trace in point 8 vs `fci.direct_spin1.make_rdm12`; and the
    energy reconstruction gate
    ```python
    e_rec = np.einsum('pq,pq->', h1e, dm1) + 0.5*np.einsum('pqrs,pqrs->', g2e, dm2) + ecore
    assert abs(e_rec - e_dmrg) < 1e-8
    ```
    Plus the **integral-normalization gate** for 2.6a, the likeliest first bug: feed the *same*
    physical system once through `CASCI` (packed ERIs) and once through `UCASCI` (dense tuples) on a
    closed-shell RHF=UHF case and require the same energy. A stray `restore(1)` on either path
    changes the Hamiltonian and this catches it immediately.
20. `test_casci.py` / `test_casscf.py` — CAS(6,6) H6 chain: DMRG-CASCI at large `max_bond` vs
    `mcscf.CASCI`, and DMRG-CASSCF total energy + converged `mo_coeff` vs `mcscf.CASSCF`, first
    with `fcistub`, then with the CPU-only real engine.
20b. `test_ucasci.py` / `test_ucasscf.py` — the unrestricted twins, on an open-shell case where α/β
    orbitals genuinely differ (the N₃ doublet from
    [examples/qops/uhf_n3_block2.py](examples/qops/uhf_n3_block2.py) is already set up for this, or
    an O₂ triplet CAS): energies vs `mcscf.UCASCI`/`UCASSCF`, and the ⟨S²⟩ cross-check from point 9 —
    PySCF's `spin_op.spin_square(..., fcisolver)` against the engine's `measure_s2(ab_ovlp=W)`.
    These two implementations are independent ports of `spin_square_general`, so agreement is a real
    gate on both.

### Phase 6 — cluster and docs

21. `examples/scf/casci_n2.py` (small, runnable anywhere),
    `examples/scf/ucasscf_n3.py` (open-shell doublet, reusing the UHF integral setup from
    [examples/qops/uhf_n3_block2.py](examples/qops/uhf_n3_block2.py)), and
    `examples/scf/casscf_benzene_cas3030.py` reusing the geometry and CAS from
    [examples/qops/block2_benzene_cas3030_hpc.py](examples/qops/block2_benzene_cas3030_hpc.py).
22. Submission recipe in the example header: `MPIPREFIX = 'srun --mpi=pmix -n 8'`,
    `QOPS_CONTAINER = 'singularity exec --nv dmrg_qops.sif'`, `ooc=True`, `scratch_dir` on
    node-local disk.
23. Add a `docs/pyscf.qmd` chapter (the docs site is Quarto, built from `docs/`) covering the
    attribute↔gate mapping and the limitations table.
24. Optional: `pip install -e python/` packaging so `gpu_dmrg_scf` is importable without
    `PYTHONPATH` juggling; keep `_dmrg_qops` discovery via `QOPS_MODULEPATH` since it is a build
    artifact.

---

## 5. Known limitations to document up front

| dmrgscf feature | status here | why |
|---|---|---|
| `nroots > 1`, `weights`, state-average, state-specific | unsupported | single-root engine |
| point-group symmetry (`orbsym`, `wfnsym`, `irrep`) | ignored (warned) | no irrep gate in qops |
| 3-/4-RDMs, `trans_rdm12`, NEVPT2 | unsupported | not implemented in the engine |
| MPS restart / `fullrestart` / cheap `approx_kernel` | **out of scope (this revision)** | needs portable MPS save/load in C++ |
| `noise`, `twodot_to_onedot` | n/a | two-site only, no noise term |
| S²-adapted (SU(2)) solve | **never** — SZ only | by design; ⟨S²⟩ is measured, not imposed |
| spin-adapted ⟨S²⟩ stub | *better* — real measurement | SZ engine + `measure_s2` |
| `UCASCI` / `UCASSCF` | **supported, core scope** | native UHF constructor; dmrgscf has none |

Because the engine is SZ, a restricted CASSCF here is *not* spin-adapted either: it targets
`(N, 2Sz)` and can in principle land on a spin-contaminated solution that an SU(2) code could not.
That is exactly why `spin_square` is wired to a real measurement rather than the `S(S+1)` stub
dmrgscf can afford — ⟨S²⟩ is a result to check, not a known constant.

**Cost warning to put in the docs.** Without restart, every CASSCF macroiteration pays a full
warm-up, the full sweep schedule, *and* a full exact RDM pass (~1 sweep). For CAS(30,30) at
M = 2000 that dominates the wall clock. Mitigations: keep `mc.max_cycle_macro` small, use
`approx_n_sweeps` aggressively, or prefer a CASCI-on-good-orbitals workflow. The natural
optimization later is MPS persistence across calls — which is the one item that requires new C++.

## 6. Suggested order of work

Phase 0 → 1 → 5.17 (stub) → 2 → 5.18-20b (gates green on the stub) → 3 → re-run the gates on the
CPU build → 4 → 6. The stub lands before the real child on purpose: it makes every convention bug
reproducible on a laptop in a second, instead of on a GPU node in an hour.

Within phase 2, do restricted and unrestricted **together**, not in sequence. They share `kernel`
and differ only in the four points of 2.6 — the integral-normalization branch (2.6a) and the
`make_rdm12s` shape (2.6b) are each two lines, and writing them at the same time as their restricted
counterparts is what keeps the asymmetries visible instead of discovered later.
