# su2_ref/ — reference tables for the SU(2) C++ gates

Written by an independent Python oracle of the spin-adapted algebra (exact values cross-checked
against sympy); the C++ tests locate this directory through the environment variable
`EXA_DMRG_SU2_REF_DIR`, which `cpp/tests/CMakeLists.txt` sets. Angular momenta are doubled
integers, sector keys are the strings "N,2S", and a reduced operator is

    {"two_k": 2k, "dn": dN, "blocks": [{"bra": "N',2S'", "ket": "N,2S", "data": [[...]]}]}

whose rows/columns index the multiplets of the sector in the order given by the file's `mults`
table (`mults["N,2S"]` lists `{mult, path}` in that order; `path` is the chain of intermediate
total spins of the successive coupling, i.e. the canonical coupling order of a grown block).
All-zero blocks are omitted.

| file | content |
|---|---|
| `wigner.json` | `cg`, `six_j`, `nine_j`: rows of doubled arguments followed by the value; one row in ten violates a triangle and must return exactly 0 |
| `c_adj.json` | rows `[2S', 2S, 2k, c_adj]` for 2S, 2S' <= 8 |
| `f1_large.json` | the same rows at large block/total spins (20, 41, 60 +- 1) with dot spin and ranks <= 2 — the engine's actual shape |
| `f1.json` | rows `[2S_L', 2S_L, 2k1, 2s', 2s, 2k2, 2S', 2S, 2k, f1]`, all spins <= 6, nonzero only |
| `f2.json` | rows `[2S_s', 2S_s, 2S_e', 2S_e, 2S, 2k, f2]`, spins <= 6, nonzero only |
| `f3.json` | rows `[2S_sys, 2s2, 2S_sys', 2S_R, 2S, 2S_env, f3]`, spins <= 6, nonzero only |
| `f4.json` | rows `[2S', 2S'', 2S, 2k1, 2k2, 2k, f4]`, spins <= 6, nonzero only |
| `couple_m1.json`, `couple_m2.json`, `couple_m3.json` | the coupled basis of m orbitals: `u` (Fock x coupled), `labels` `[N, 2S, 2M, mult]`, `sectors`, `mults` |
| `dot_reduced.json` | the single-orbital reduced operators cre/des/A/B per rank |
| `h4_reduced.json` | H4/STO-3G: `site` (the 1\|1\|1\|1 blocks), `block2` (the exact two-orbital block), `comp2` (S~/P/QC/QX on C = {2,3} for external i, j in {0,1}), `comp1` (the FOLDED S'/P'^k/Q'^k the init block stores, on C = {3} for i, j in {0,1,2}), `block2_comp` (the folded S'/P'/Q' of the grown block {0,1} for externals {2,3}), `block3` (the block {0,1,2} grown twice: all normal operators, H, and the folded S'/P'/Q' for the external {3}), `bond22_spectra` (the full spectrum of the reduced two-site bond Hamiltonian at the 2\|2 split per target sector), `cross` (H_cross of the 2\|2 split, its six families and their scalars), `sector_minima` |
| `rdm_map.json` | per 2S: `one[aa\|bb][2K]` and `two[aa\|bb\|ab]["2k1,2k2,2K"]` coefficients |
| `su2_coeffs.json` | the six Hamiltonian scalars (written by `hamiltonian.py`) |
| `su2_recipe_coeffs.json` | the S-growth recipe: rank-channel weights per term type, for the system side (`sys`, X ⊗ p) and the environment side (`env`, p ⊗ X); labels name the X operator and the site operator of the term |
