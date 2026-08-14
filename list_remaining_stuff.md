Outstanding, non-multi-GPU
Tests and coverage
1. Bond-dimension convergence gate — nothing in the suite sweeps max_bond; every physics test pins it at 4**(ncas//2). This is precisely why issue #5 slipped through: test_spin_multiplicities.py runs the affected OH cell and passes because bd=64 is clean. A gate asserting E(M) is non-increasing and converges to CASCI would catch trapping directly. ~1 day — top of the list, and the prerequisite for 4 and 8.

2. The truncated regime is barely tested — test_engine_gates.py is the only place dw > 0 at all. Everywhere else DMRG is an expensive FCI, so the dw-aware tolerance machinery in _common.py (max(1e-9, 50·dw)) essentially never engages, and no RDM or entropy assertion has ever run against a genuinely truncated state. Largely folds into 1.

3. approx_kernel's cheaper schedule — assert that approx_n_sweeps and approx_e_conv reach the engine and reduce work, and that the tol refinement restricted CASSCF passes actually fires. ~2 h.

4. project() is not exposed from Python — DMRGCI has no passthrough; the extrapolation ladder is C++-only. Needs 1 first, since it ramps straight through the #5 band. ~3 h.

5. OOC at a scale where it matters — gated for bit-identity on 6 orbitals, where paging is trivial. Nothing exercises the pager under real memory pressure. ~3 h.

6. Two upstream cases I flagged but never probed — test_ucasci.test_spin_asymmetric_ncore (tuple ncore with ncore_a != ncore_b) and the 0-core / 0-virtual edges on the unrestricted path. ~30 min to find out, possibly 1-2 tests.

7. (you declined this one) GPU CTest variants for qops_rdm / qops_measure — still CPU-only, and it needs C++ changes.

Examples
8. Convergence checking — the most valuable one to write given #5: bond-dimension ladder + dw extrapolation + the energy-reconstruction invariant, showing how to tell a converged run from a trapped one. Same insight as 1, from the user's side. ~3 h.

9. Orbital analysis — mutual_information / orbital_entropy / spin_orbital_entropy. The MI heatmap for active-space selection is the reason they were forwarded, and no example uses them. ~2 h.

10. A DMRG-scale run — every example sits at ≤8 orbitals near the exact ceiling, a regime where pyscf's own CASCI is strictly better. Nothing demonstrates why you'd use this engine: an active space beyond exact CI, with ooc and a bond-dimension ladder. ~3 h. (Note this one needs 1/8 to be honest about its own convergence.)

Docs
11. docs/pyscf.qmd doesn't exist — the interface is documented only in python/README.md, which Quarto never renders, so the published site has no page for it. docs/_quarto.yml lists only Home/Theory/API/Examples/Performance, and new pages must be added there by hand. ~3 h.

Housekeeping
12. n2_6e6o_ccpvdz.fcidump is still untracked at the repo root. A /*.fcidump ignore rule covers it without touching the intentionally-tracked tests/data/*.fcidump. ~2 min.

13. Four commits sit unpushed on feat/pyscf_interface: c0bd7d7, f368331, da3454a, 538a008.

Recommended order: 1 + 8 together, since they're the same insight from the two sides and both are direct consequences of #5 — and 4, 10 and any large production run all depend on having them. Then 3 and 6 as cheap fill-ins, then 9 and 11.

Want me to push the four commits, and start on 1 + 8?