# Heat-bath CI on SBD

From a bare machine to six HCI expansion rounds on a (100e,100o) active space — with the flag
settings, rank layout and known rough edges that only bite at that size.

| | |
|---|---|
| repo | https://github.com/r-ccs-cms/sbd |
| licence | Apache 2.0 |
| app | `apps/chemistry_gdb_selected_basis_diagonalization` |
| verified against | commit `02324ee` (v1.3.0 line) |

Steps 0–5 are an ordered sequence. The two reference sections at the end are not.

---

## 0. Dependencies

SBD is header-only — there is nothing to install, only to compile against. You need MPI, OpenMP,
BLAS/LAPACK, a C++17 compiler, and CMake ≥ 3.20 for the preset route.

```bash
# macOS
brew install open-mpi libomp openblas cmake

# Debian / Ubuntu
sudo apt install build-essential cmake libopenmpi-dev libopenblas-dev liblapack-dev
```

On a cluster, load the site modules instead — SBD is plain MPI + OpenMP + LAPACK, so the vendor
toolchain (Cray PE, Intel oneAPI, NVHPC) works without special handling.

---

## 1. Clone

```bash
git clone https://github.com/r-ccs-cms/sbd.git
cd sbd
```

> **Note.** `tools/uhf_validation/` is **not** in the upstream repo — it is local, untracked work in
> the existing checkout. Copy that directory over by hand if you end up needing the unrestricted
> FCIDUMP writer (step 3).

---

## 2. Compile the solver

Use the CMake presets. The target is `gdb_diag` — the general-determinant-basis app, which is the one
that carries the heat-bath expansion. The TPB app does not.

```bash
cmake --preset linux-cpu          # or macos-cpu
cmake --build build/linux-cpu --target gdb_diag -j

# -> build/linux-cpu/apps/chemistry_gdb_selected_basis_diagonalization/gdb_diag
```

Presets are Release + `SBD_GPU_BACKEND=none` and resolve MPI, OpenMP, BLAS and LAPACK through
`find_package`. There is also a hand-rolled Makefile route (edit
`apps/chemistry_gdb_selected_basis_diagonalization/Configuration`, then `make`, producing `diag` in
place) — that is what the UHF validation script drives, and it is the fallback if `find_package`
misfires on a site toolchain.

### Only if your integrals are unrestricted

The `_UHF` variant is a compile-time macro with no CMake option, so pass it as a flag into a
*separate* build directory — never overwrite the stock binary, since the two read incompatible
FCIDUMP index conventions:

```bash
cmake -S . -B build/uhf -DCMAKE_BUILD_TYPE=Release \
      -DSBD_GPU_BACKEND=none -DCMAKE_CXX_FLAGS=-D_UHF
cmake --build build/uhf --target gdb_diag -j
```

---

## 3. Write the FCIDUMP

First settle whether the active space is genuinely unrestricted. At 100 orbitals this is a 4×
difference in file size and write time, so it is worth two lines of numpy:

```python
import numpy as np
d = np.load("ham.npz")
print(np.abs(d["h1"][0] - d["h1"][1]).max())   # h1_a vs h1_b
print(np.abs(d["h2"][0] - d["h2"][2]).max())   # h2_aa vs h2_bb
```

**Both ≈ 0 — restricted, take this route.** An RHF/ROHF-based CAS. Write a plain FCIDUMP with
spatial indices `1..NORB`; the stock build replicates to both spins internally. Stock `gdb_diag`, no
macro, ~12.75M integral lines, ~570 MB.

**Either ≠ 0 — unrestricted, needs the macro.** Use `unrestricted_FCIDUMP`, which writes SBD's
interleaved spin-orbital labels (`2p+spin+1`). Requires the `build/uhf` binary. ~51M lines, ~2.3 GB.

It is an installed module of this repo (`pip install -e python/`, see
[python/README.md](python/README.md) §2), not a script to copy out of `tools/uhf_validation/`, and it
takes the active space in exactly the form `get_h1eff()`/`get_h2eff()` return it:

```python
from unrestricted_FCIDUMP import unrestricted_FCIDUMP

h1_cas, ecore = mc.get_h1eff()          # (h1_a, h1_b)
unrestricted_FCIDUMP(h1_cas, mc.get_h2eff(), (na, nb), "fcidump.txt", h0=ecore)
```

The index convention is the whole point of the file and is round-trip gated by
[tests/python/test_unrestricted_fcidump.py](tests/python/test_unrestricted_fcidump.py) — a blocked
(`b…b a…a`) writer produces a file of identical size and identical values that SBD reads without
complaint and answers wrongly.

For the restricted route, PySCF writes it directly and takes the ERI already packed — you never
materialise the dense 100⁴ block:

```python
from pyscf import ao2mo, tools

h1_cas, ecore = mc.get_h1eff()
eri_cas       = mc.get_h2eff()          # packing varies; restore(8,...) normalises it

tools.fcidump.from_integrals("fcidump.txt", h1_cas,
                             ao2mo.restore(8, eri_cas, ncas),
                             ncas, (na, nb), nuc=ecore, ms=na-nb)
```

> **Note.** Both writers loop in pure Python, one `write` per integral — budget 10–20 minutes for
> 12.75M lines. You pay it once, so it is usually not worth vectorising unless you regenerate
> integrals repeatedly.

---

## 4. Seed determinant

Bootstrap from Hartree–Fock, not CISD. At (100e,100o) the CISD space *is* ~9.3M determinants, so
seeding with it makes round one a 10⁷-parent expansion. Seeding from HF costs about a second, and the
survivors of round one are a magnitude-screened CISD — which is what you actually wanted.

SBD's determinant convention is interleaved: bit *i* counting from the right is spin-orbital *i*,
with `2p` = α orbital *p* and `2p+1` = β orbital *p*. For 50α/50β that means spin-orbitals 0–99
occupied:

```bash
python3 -c "print('0'*100 + '1'*100)" > dets.txt
```

> **Note.** This is *not* sqd-lite's convention (blocked, MSB-first, `b…b a…a`). You cannot import an
> sqd-lite determinant list here anyway — its `Det` is a pair of `uint64_t`, so it caps at 64 spatial
> orbitals.

---

## 5. Drive the HCI loop

One invocation of `gdb_diag` = one Davidson solve, then one heat-bath expansion, then exit.
`--iteration` is Davidson restarts, **not** HCI macro-iterations. So the outer loop is yours: each
round writes its new basis to the carryover files, and you feed those back as `--detfiles`.

```bash
#!/usr/bin/env bash
set -euo pipefail

DIAG=build/linux-cpu/apps/chemistry_gdb_selected_basis_diagonalization/gdb_diag
NP=${NP:-16}                # ranks; see rank layout below
DETS=dets.txt               # HF seed for round 0

# eps1 schedule: loose early, tight late. Tune to your target basis size.
CUTOFF=(2e-3 1e-3 5e-4 2e-4 1e-4 5e-5)
# |c|^2 parent cut. Cost is LINEAR in the parent count -- this is the real knob.
TRUNC=(0 1e-8 1e-8 1e-9 1e-9 1e-10)

for ((k=0; k<6; k++)); do
  OUT=co_$(printf %02d $k)_
  # block size is NOT clamped to the basis dimension; round 0 has n=1
  if ((k == 0)); then BLOCK=1; NDAV=1; else BLOCK=10; NDAV=8; fi

  mpirun -np "$NP" "$DIAG" \
    --fcidump fcidump.txt \
    --detfiles "$DETS" \
    --b_comm_size "$NP" --t_comm_size 1 \
    --method 0 --block $BLOCK --iteration $NDAV --tolerance 1e-6 \
    --carryover_type 2 \
    --heatbath_cutoff "${CUTOFF[k]}" \
    --heatbath_truncation "${TRUNC[k]}" \
    --carryovername "$OUT" \
    --init 0 --shuffle 0 --rdm 0 \
    | tee "iter_$(printf %02d $k).log"

  # carryover writes one file per rank: <name>000000.txt, 000001.txt, ...
  DETS=$(ls "${OUT}"*.txt | paste -sd, -)
  echo "iter $k -> $(cat ${OUT}*.txt | wc -l) determinants"
done

grep 'sbd: Energy' iter_*.log
```

### Why these flags

| Flag | Setting | Reason |
|---|---|---|
| `--carryover_type` | `2` | Enables heat-bath expansion. Never `3` at this size: the lookup variant materialises all 1.5M double-excited half-determinants *per unique α string*, ~100 MB each. |
| `--heatbath_cutoff` | ε₁ schedule | The HCI selection threshold on `|H_ij·c_i|`. There is no target-size mechanism, so you tune it per round by hand. |
| `--heatbath_truncation` | \|c\|² cut | Your actual cost control — expansion is linear in the parent count, and the cutoff only filters after the matrix element is already paid. Note it tests `|c|²`, not `|c|`. Default `0.0` makes every determinant a parent. |
| `--carryovername` | prefix | Output prefix. **Not** `--carryoverfile` — that is what the shipped `run.sh` passes, and it is silently ignored, so you get no output at all. |
| `--b_comm_size` | `= NP` | Forces `h_comm_size = 1`. Required — see the misalignment warning below — and it also avoids replicating the basis across `h_comm`. |
| `--method` | `0` | Matrix-free H·v. Switch to `1` only if you have the memory to store the projected Hamiltonian. |

### ⚠ Correctness — do not skip

`HeatbathExpansion` slices the determinant list across `x_comm` but passes the *full* coefficient
vector (`include/sbd/chemistry/gdb/expansion.h:700-708`). The inner loop indexes `w[idet]` with an
offset local to the slice, so it screens with the wrong coefficients whenever
`h_comm_size × t_comm_size > 1`. The resulting subspace is still valid and the energy still
variational — but selection quality degrades and results depend on rank layout. Keep
`--b_comm_size = NP` and `--t_comm_size 1` until that is fixed.

---

## Reference: rank layout

Pack **few MPI ranks per node with many OpenMP threads each**, not one rank per core. `LoadFCIDump`
parses on rank 0 and broadcasts to every rank, where `fcidump.integrals` lives as a vector of
`(value,i,j,k,l)` tuples — roughly 400 MB at 100 orbitals — and it stays alive alongside the ~100 MB
packed `I2.store` for the whole run. That is ~500 MB of duplicated integral tables *per rank*, before
a single determinant is stored. Sixty-four ranks on a node would be 32 GB of pure duplication.

You lose nothing by consolidating: both the expansion and the H·v kernel are OpenMP-parallel inside
each rank.

```bash
mpirun -np 16 --map-by socket:PE=8 -x OMP_NUM_THREADS=8 ...
```

> **Note.** The same parse happens at the start of all six runs. `main.cc:114-115` calls
> `MpiBcast(fcidump,...)` twice — idempotent, but it doubles the broadcast of ~570 MB. Worth deleting
> one line before you pay it six times.

---

## Reference: what this will cost

The Davidson side is well optimised: `gdb::mult` walks a precomputed lookup of α-strings *already in
the basis* and finds partners by binary search, so cost per row is the number of connections actually
present. The expansion is the opposite — it enumerates every single and double of every parent and
computes `H_ij` *before* testing the cutoff. Despite the name, there is no magnitude-ordered
candidate list and no early break.

Per parent determinant at 50α/50β in 100 orbitals:

| Excitation class | Candidates |
|---|---|
| singles α + β | 5,000 |
| doubles αα + ββ | 3,001,250 |
| doubles αβ (mixed) | 6,250,000 |
| **every one gets a matrix element** | **9,256,250** |

At roughly 0.2–1 s per parent per core, an iteration costs about `N_parents × 0.5 s ÷ n_cores`:

| Basis size | Core-hours / iteration | On 512 cores |
|---|---|---|
| 10⁵ | ~14 | ~2 minutes |
| 10⁶ | ~140 | ~16 minutes |
| 10⁷ | ~1,400 | ~3 hours |

Six rounds growing into the 10⁶–10⁷ range puts the expansions at 10³–10⁴ core-hours. Comfortable on a
few hundred cores; hopeless on a workstation. The Davidson solves will be the cheap part — plan the
allocation around the expansion, and treat `--heatbath_truncation` as the dial that keeps it
affordable.

If this becomes the bottleneck in practice, the fix is a presorted integral-magnitude table with an
early break — the actual heat-bath trick — in front of the expansion loop. That is the change that
would make (100e,100o) comfortable rather than merely possible.

---

**Caveats on the numbers above.** The core-hour figures rest on a 0.2–1 s per-parent-per-core estimate
for `TwoExcite` throughput on 200-bit determinants, derived from the enumeration counts rather than
measured — benchmark one small round before sizing an allocation. The ε₁ and truncation schedules in
the loop script are placeholders with plausible magnitudes, not tuned values.

Cite: [arXiv:2511.00224](https://arxiv.org/abs/2511.00224) — *Closed-loop calculations of electronic
structure on a quantum processor and a classical supercomputer at full scale*.
