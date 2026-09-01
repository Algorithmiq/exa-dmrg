# C++ smoke test (trivial, no framework).
add_executable(test_core test_core.cpp)
target_link_libraries(test_core PRIVATE dmrg_common)
add_test(NAME core_smoke COMMAND test_core)

# FCIDUMP reader test (hand-written tiny fixture).
add_executable(test_fcidump test_fcidump.cpp)
target_link_libraries(test_fcidump PRIVATE dmrg_common)
add_test(NAME fcidump COMMAND test_fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/tiny.fcidump)

# FCIDUMP reader test against a real PySCF-written file (H2/STO-3G).
add_executable(test_fcidump_pyscf test_fcidump_pyscf.cpp)
target_link_libraries(test_fcidump_pyscf PRIVATE dmrg_common)
add_test(NAME fcidump_pyscf COMMAND test_fcidump_pyscf
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump)

# SZ quantum-number test (header-only type).
add_executable(test_quantum_number test_quantum_number.cpp)
target_link_libraries(test_quantum_number PRIVATE dmrg_common)
add_test(NAME quantum_number COMMAND test_quantum_number)

# Block-sparse tensor layer (DenseMatrix, Basis, BlockMatrix).
add_executable(test_block_matrix test_block_matrix.cpp)
target_link_libraries(test_block_matrix PRIVATE dmrg_common)
add_test(NAME block_matrix COMMAND test_block_matrix)

# Single-site states and second-quantized operators (fermion algebra).
add_executable(test_site test_site.cpp)
target_link_libraries(test_site PRIVATE dmrg_common)
add_test(NAME site COMMAND test_site)

# MPS data structure: product states, quantum-number flow, overlap/norm.
add_executable(test_mps test_mps.cpp)
target_link_libraries(test_mps PRIVATE dmrg_mpo)
add_test(NAME mps COMMAND test_mps)

# Dense symmetric eigensolver (LAPACK wrapper).
add_executable(test_linalg test_linalg.cpp)
target_link_libraries(test_linalg PRIVATE dmrg_common)
add_test(NAME linalg COMMAND test_linalg)

# Full many-body Hamiltonian vs PySCF FCI (validates integrals + fermion signs).
add_executable(test_full_hamiltonian test_full_hamiltonian.cpp)
target_link_libraries(test_full_hamiltonian PRIVATE dmrg_common)
add_test(NAME full_hamiltonian COMMAND test_full_hamiltonian
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump -1.137283834489
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)

# qops engine Q0: explicit operator construction (JW signs, integrals, block H)
# vs second quantization + FCI.
add_executable(test_qops_ops test_qops_ops.cpp)
target_link_libraries(test_qops_ops PRIVATE dmrg_qops)
add_test(NAME qops_ops COMMAND test_qops_ops
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)

# qops engine Q1a: factorized complementary-operator H (NC partition) reconstructs
# the true many-body H on an L|R split (validates S,P,Q, the µ-enumeration and all
# fermion signs). Checked on H2 and H4.
add_executable(test_qops_factorized test_qops_factorized.cpp)
target_link_libraries(test_qops_factorized PRIVATE dmrg_qops)
add_test(NAME qops_factorized_h2 COMMAND test_qops_factorized
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump)
add_test(NAME qops_factorized_h4 COMMAND test_qops_factorized
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# qops engine Q1b: blocking recursion (grow_block) reproduces explicit operators +
# FCI, validating the tensor-product + Jordan-Wigner step of renormalization.
add_executable(test_qops_block test_qops_block.cpp)
target_link_libraries(test_qops_block PRIVATE dmrg_qops)
add_test(NAME qops_block COMMAND test_qops_block
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)

# qops engine Q2 (matvec kernel): factorized H_eff·Ψ == H_full·Ψ (the contraction
# the batched/GPU matvec will run), on H2 and H4.
add_executable(test_qops_matvec test_qops_matvec.cpp)
target_link_libraries(test_qops_matvec PRIVATE dmrg_qops)
add_test(NAME qops_matvec_h2 COMMAND test_qops_matvec
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump -1.137283834489)
add_test(NAME qops_matvec_h4 COMMAND test_qops_matvec
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)

# qops engine Q2 (renormalization recursion): complementary P,Q updated from stored
# block operators + new site (KY09 Eq.27-style) reproduce explicit comp_P/comp_Q
# (lossless C=I) — validates the recursion term enumeration + signs.
add_executable(test_qops_renorm test_qops_renorm.cpp)
target_link_libraries(test_qops_renorm PRIVATE dmrg_qops)
add_test(NAME qops_renorm COMMAND test_qops_renorm
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# qops engine Q2 (left growth): grow_renorm_left reproduces explicit operators.
add_executable(test_qops_renorm_left test_qops_renorm_left.cpp)
target_link_libraries(test_qops_renorm_left PRIVATE dmrg_qops)
add_test(NAME qops_renorm_left COMMAND test_qops_renorm_left
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# qops engine Q2 (truncated renormalization end-to-end): grow_renorm blocks
# (lossless + density-matrix-truncated) -> RenormBlock matvec -> Lanczos == FCI.
add_executable(test_qops_truncate test_qops_truncate.cpp)
target_link_libraries(test_qops_truncate PRIVATE dmrg_qops)
add_test(NAME qops_truncate COMMAND test_qops_truncate
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)

# qops engine (sweep driver): two-site finite DMRG sweep == FCI (lossless bond).
add_executable(test_qops_sweep test_qops_sweep.cpp)
target_link_libraries(test_qops_sweep PRIVATE dmrg_qops)
add_test(NAME qops_sweep COMMAND test_qops_sweep
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)

# Measurement pass (session post-run observables): the converged sector states are exact Ŝ²
# eigenstates at lossless bond dimension — singlet sector → 0, triplet sector → 2 — the
# single-orbital entropies obey their invariants, and the discarded weight is gated at both
# ends (lossless → 0, truncated → positive). In-RAM and OOC retention paths.
add_executable(test_qops_measure test_qops_measure.cpp)
target_link_libraries(test_qops_measure PRIVATE dmrg_qops)
add_test(NAME qops_measure COMMAND test_qops_measure
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)
# RDMs + mutual information (session rdm pass): 1-/2-RDM anchors + sum rules + energy
# reconstruction, spatial MI vs the mode-reordering partial-trace truth (== Block2), pure-state
# identities on H2; in-RAM + OOC retention, project cache invalidation. The Li/def2-SVP CAS(5,3)
# case is the degenerate-atom regression: an all-lossless open-shell run whose cold start once
# converged onto an excited state (E right, retained state — and hence the RDMs — wrong).
add_executable(test_qops_rdm test_qops_rdm.cpp)
target_link_libraries(test_qops_rdm PRIVATE dmrg_qops)
add_test(NAME qops_rdm COMMAND test_qops_rdm
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/beh2_631g_cas44.fcidump)
# Energy-convergence criterion (e_conv): early stop at the reference energy with the measurement
# pass finished, an unreachable criterion exhausts n_sweeps (warning path), and the session
# retains the early-stopped state correctly.
add_executable(test_qops_conv test_qops_conv.cpp)
target_link_libraries(test_qops_conv PRIVATE dmrg_qops)
add_test(NAME qops_conv COMMAND test_qops_conv
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)
# Bond-dimension projection (session project): down-projection is variational with positive dw
# and lands near a direct truncated run; projecting back up recovers FCI; measurements work on
# the projected state; both resume directions + both retention paths.
add_executable(test_qops_project test_qops_project.cpp)
target_link_libraries(test_qops_project PRIVATE dmrg_qops)
add_test(NAME qops_project COMMAND test_qops_project
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)
# MPS restart (session restart): the blocks are REBUILT against a new Hamiltonian while the
# retained isometry chain is reused as the warm-up seed — the CASSCF macroiteration path, and the
# seeding primitive an external MPS import lands on. Oracle: the exact energy is invariant under an
# orthogonal orbital rotation, so on lossless H4 cold(rotated) == seeded(rotated) == FCI. Truncated
# N2 then gates what invariance cannot: one seeded sweep recovers a converged energy (the rebuild
# is the same state), a restart is never worse than what it resumes from, and seeding changes only
# how fast a run converges, not where. Both retention paths + the guard rails.
add_executable(test_qops_restart test_qops_restart.cpp)
target_link_libraries(test_qops_restart PRIVATE dmrg_qops)
# M=96 / 12 sweeps for the truncated N2 half: BELOW that the cell traps (issue #5) and cold vs
# seeded measures the trapping, not the restart — 1.7e-02 apart at M=24, 1.3e-04 at M=48, 2e-11 at
# M=96. The binary asserts convergence rather than assuming it, so a regression here reports "did
# not converge" instead of a misleading energy gap.
add_test(NAME qops_restart COMMAND test_qops_restart
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump 96 12)
set_tests_properties(qops_restart PROPERTIES
                     ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
# MPS seeding (session export_mps/seed_mps): a right-canonical chain built OUTSIDE the engine
# becomes the warm-up's isometries — the landing site for the CI/CISD starting guess that
# python/ci_to_mps.py produces. Oracle: restart(). Both routes reseed the driver with the same chain,
# one passing the BlockC through and one round-tripping it via dense + quantum numbers, and
# qops_blockc already proves that round trip bit-identical — so the gate is EQUALITY, no
# tolerance. A tolerance would hide precisely the failures that matter here (a permuted sector
# list, a mislabelled kept state) since they move the energy by less than any convergence
# threshold while corrupting the basis. Also gates the validation, including the negative control
# for SECTOR PURITY: an orthogonal mixing of two kept states from different sectors leaves the
# chain normalized, orthonormal, sector-ordered, correctly labelled and even dominant-row
# identical — so blockc_from_dense's QN inference cannot see it — and the test asserts both that
# it is rejected and that disarming the check changes the energy.
add_executable(test_qops_seed test_qops_seed.cpp)
target_link_libraries(test_qops_seed PRIVATE dmrg_qops)
add_test(NAME qops_seed COMMAND test_qops_seed
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump 24 3)
set_tests_properties(qops_seed PROPERTIES
                     ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
# Same sweep through the device-resident GpuComp path (DMRG_QOPS_GPU). On a machine without a GPU
# the gate falls back to the CPU CompBatched, so this stays green everywhere; on a GPU it exercises
# the wired end-to-end path (H4 = FCI).
add_test(NAME qops_sweep_gpu COMMAND test_qops_sweep
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)
set_tests_properties(qops_sweep_gpu PROPERTIES
                     ENVIRONMENT "DMRG_QOPS_GPU=1;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
# Same GPU sweep with ROLLING forming FORCED (DMRG_COMP_FORM_RESIDENT=0) — small systems always
# fit resident, so without this the rolling-mode plan machinery (the per-chunk cform build + its
# parallel scatter) is never exercised locally. Bit-identical energy to resident mode (rolling only
# changes the forming schedule/VRAM, not the math). OMP threads left free so the parallel cform
# scatter runs multi-threaded here.
add_test(NAME qops_sweep_gpu_rolling COMMAND test_qops_sweep
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)
set_tests_properties(qops_sweep_gpu_rolling PROPERTIES
                     ENVIRONMENT "DMRG_QOPS_GPU=1;DMRG_COMP_FORM_RESIDENT=0")
# qops engine (block-sparse migration, stage A): BlockVec block-sparse wavefunction type —
# round-trip vs dense + sector dot/axpy/norm match dense. No engine behaviour change.
add_executable(test_qops_blockvec test_qops_blockvec.cpp)
target_link_libraries(test_qops_blockvec PRIVATE dmrg_qops)
# H4 lossless: a fully-populated target sector (real ~7x compression). N2: broad multi-sector
# coverage for the round-trip/ops exactness (capped blocks → thin fill, but the type stays exact).
add_test(NAME qops_blockvec COMMAND test_qops_blockvec
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)
add_test(NAME qops_blockvec_n2 COMMAND test_qops_blockvec
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)

# qops engine (block-sparse migration, stage B2): block-sparse matvec apply_bs == dense apply.
add_executable(test_qops_bsmatvec test_qops_bsmatvec.cpp heff_dense_oracle.cpp)
target_link_libraries(test_qops_bsmatvec PRIVATE dmrg_qops)
add_test(NAME qops_bsmatvec COMMAND test_qops_bsmatvec
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)
add_test(NAME qops_bsmatvec_h4 COMMAND test_qops_bsmatvec
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# qops engine (block-sparse migration, stage C2.2): BlockC truncation-matrix round-trip.
add_executable(test_qops_blockc test_qops_blockc.cpp)
target_link_libraries(test_qops_blockc PRIVATE dmrg_qops)
add_test(NAME qops_blockc COMMAND test_qops_blockc
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)

# qops engine (block-sparse migration, stage C2.3): block-sparse predict == dense predict.
add_executable(test_qops_predict_bs test_qops_predict_bs.cpp)
target_link_libraries(test_qops_predict_bs PRIVATE dmrg_qops)
add_test(NAME qops_predict_bs COMMAND test_qops_predict_bs
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)

# qops engine (block-sparse migration, stage C3): block-sparse renormalization grow_renorm_bs /
# grow_renorm_left_bs (Cᵀ O C via bs_matmul, no dense projection) == dense grow_renorm bit-for-bit.
add_executable(test_qops_grow_bs test_qops_grow_bs.cpp)
target_link_libraries(test_qops_grow_bs PRIVATE dmrg_qops)
add_test(NAME qops_grow_bs COMMAND test_qops_grow_bs
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)

# qops engine (block-sparse migration, stage C3): block-sparse decimation decimate_sys_bs /
# decimate_env_bs (per-sector ρ + per-sector eigh → BlockC, no dense ρ, no dense C) ==
# blockc_from_dense(sector_vecs(density_*)) bit-for-bit.
add_executable(test_qops_decimate_bs test_qops_decimate_bs.cpp)
target_link_libraries(test_qops_decimate_bs PRIVATE dmrg_qops)
add_test(NAME qops_decimate_bs COMMAND test_qops_decimate_bs
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)

# qops engine (out-of-core, stage 1): write_renorm_block / read_renorm_block round-trip a
# block-sparse renormalized block bit-for-bit through a binary stream (foundation for paging
# blocks to disk so peak RAM is O(1-2 bonds) instead of O(K bonds)).
add_executable(test_qops_serialize test_qops_serialize.cpp)
target_link_libraries(test_qops_serialize PRIVATE dmrg_qops)
add_test(NAME qops_serialize COMMAND test_qops_serialize
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)

# qops engine (out-of-core, stage 3): a full DMRG with DMRG_QOPS_OOC=1 (blocks paged to disk,
# O(1-bond) sliding window) == the in-memory path bit-for-bit, run deterministically.
add_executable(test_qops_ooc test_qops_ooc.cpp)
target_link_libraries(test_qops_ooc PRIVATE dmrg_qops)
add_test(NAME qops_ooc COMMAND test_qops_ooc
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# qops UHF: degenerate UHF (alpha=beta) reproduces the restricted energy bit-for-bit (the spin-aware
# accessor + threading plumbing). Real spin-pairing is checked vs FCI in examples/qops/uhf_check.py.
add_executable(test_qops_uhf test_qops_uhf.cpp)
target_link_libraries(test_qops_uhf PRIVATE dmrg_qops)
add_test(NAME qops_uhf COMMAND test_qops_uhf
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)

# qops engine (GPU port, step 4): the device-resident GpuComp executor == CPU CompBatched to FP64
# roundoff (<1e-10) on real bonds. Skips itself when no CUDA device is present.
add_executable(test_qops_gpu test_qops_gpu.cpp)
target_link_libraries(test_qops_gpu PRIVATE dmrg_qops)
add_test(NAME qops_gpu COMMAND test_qops_gpu
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)

# complementary-operator 1:1 Stage 1a: GPU renormalization projection (trunc_dot_bs_gpu) == CPU trunc_dot_bs.
add_executable(test_qops_gpu_renorm test_qops_gpu_renorm.cpp)
target_link_libraries(test_qops_gpu_renorm PRIVATE dmrg_qops)
add_test(NAME qops_gpu_renorm COMMAND test_qops_gpu_renorm
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)
# Same gate with the oddL borrows FORCED (CD_ODDL): at one rank the distributed-store device mode
# never activates, so without the force the dot-pair parity-borrow path (and the projection's
# ket-parity stage-A weights) would only run multi-rank — this keeps it under the serial oracle.
add_test(NAME qops_gpu_renorm_oddl COMMAND test_qops_gpu_renorm
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)
set_tests_properties(qops_gpu_renorm_oddl PROPERTIES ENVIRONMENT "CD_ODDL=1")

# complementary-operator 1:1 Stage 1a (intermediates): complementary-operator forming form_comp_P/Q (P,Q as a linear
# combination of the stored A,B — complementary-operator Eqs 22-24) == the recursion-grown X.P/X.Q, sys + env. CPU.
add_executable(test_qops_form_comp test_qops_form_comp.cpp)
target_link_libraries(test_qops_form_comp PRIVATE dmrg_qops)
add_test(NAME qops_form_comp COMMAND test_qops_form_comp
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)

# qops engine 4-index Stage 3: dot-transfer-block construction (no 4M materialization)
# reassembles exactly to grow_renorm.
add_executable(test_qops_dotblocks test_qops_dotblocks.cpp heff_dense_oracle.cpp)
target_link_libraries(test_qops_dotblocks PRIVATE dmrg_qops)
add_test(NAME qops_dotblocks COMMAND test_qops_dotblocks
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# Block-sparse operator storage: to_blocksparse/to_dense round-trip + sparsity stats.
add_executable(test_qops_blocksparse test_qops_blocksparse.cpp)
target_link_libraries(test_qops_blocksparse PRIVATE dmrg_qops)
add_test(NAME qops_blocksparse COMMAND test_qops_blocksparse
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# QC Hamiltonian MPO: algebra primitives + contraction equals the full H.
add_executable(test_mpo test_mpo.cpp)
target_link_libraries(test_mpo PRIVATE dmrg_mpo)
add_test(NAME mpo COMMAND test_mpo
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# Analytic one-electron fork MPO vs full one-electron Hamiltonian.
add_executable(test_h1_mpo test_h1_mpo.cpp)
target_link_libraries(test_h1_mpo PRIVATE dmrg_mpo)
add_test(NAME h1_mpo COMMAND test_h1_mpo
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# Bipartite max-matching / minimum vertex cover (core of optimal MPO build).
add_executable(test_bipartite test_bipartite.cpp)
target_link_libraries(test_bipartite PRIVATE dmrg_mpo)
add_test(NAME bipartite COMMAND test_bipartite)

# Folded complementary-operator MPO: contraction equals the full H (compact bond).
add_executable(test_comp_mpo test_comp_mpo.cpp)
target_link_libraries(test_comp_mpo PRIVATE dmrg_mpo)
add_test(NAME comp_mpo COMMAND test_comp_mpo
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# QC-MPO carries consistent quantum numbers on its bonds (M3a foundation).
add_executable(test_mpo_qn test_mpo_qn.cpp)
target_link_libraries(test_mpo_qn PRIVATE dmrg_mpo)
add_test(NAME mpo_qn COMMAND test_mpo_qn
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# MPO compression: lossless and bond-dimension reducing.
add_executable(test_mpo_compress test_mpo_compress.cpp)
target_link_libraries(test_mpo_compress PRIVATE dmrg_mpo)
add_test(NAME mpo_compress COMMAND test_mpo_compress
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# Block-sparse engine (M3a): <det|H|det> vs dense full Hamiltonian.
add_executable(test_dmrg_bs test_dmrg_bs.cpp)
target_link_libraries(test_dmrg_bs PRIVATE dmrg_mpo)
add_test(NAME dmrg_bs COMMAND test_dmrg_bs
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump)

# Two-site DMRG ground-state energy vs PySCF FCI (L0).
add_executable(test_dmrg test_dmrg.cpp)
target_link_libraries(test_dmrg PRIVATE dmrg_mpo)
add_test(NAME dmrg COMMAND test_dmrg
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump -1.137283834489
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)

# GPU batched-GEMM (cublasDgemmBatched) vs CPU cblas_dgemm_batch. Skips when no
# CUDA device is present, so it is harmless in CPU-only builds.
add_executable(test_cuda_gemm test_cuda_gemm.cpp)
target_link_libraries(test_cuda_gemm PRIVATE dmrg_qops)  # gpu_batched_gemm now lives in the qops engine
add_test(NAME cuda_gemm COMMAND test_cuda_gemm)

# complementary-operator 1:1 device-resident rebuild, S1: gpu_resident_batched_gemm (distinct blocks uploaded once,
# pointer-referenced, no packing — VRAM-minimal). Skips when no CUDA device is present.
add_executable(test_cuda_resident test_cuda_resident.cpp)
target_link_libraries(test_cuda_resident PRIVATE dmrg_qops)  # gpu_resident_batched_gemm now in the qops engine
add_test(NAME cuda_resident COMMAND test_cuda_resident)

# Python import test: the freshly built _dmrg extension must load and work.
add_test(
  NAME python_import
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_import.py)
set_tests_properties(python_import PROPERTIES
  ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:_dmrg_mpo>")

# End-to-end Python driver test (FCIDUMP and PySCF -> DMRG -> energy).
add_test(
  NAME driver
  COMMAND ${Python_EXECUTABLE} -m pytest -q
          ${CMAKE_CURRENT_SOURCE_DIR}/test_driver.py)
set_tests_properties(driver PROPERTIES
  ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:_dmrg_mpo>")

# gpu_dmrg_scf: the PySCF fcisolver interface (python/gpu_dmrg_scf.py) driving the qops GPU
# engine through stock mcscf.CASCI/CASSCF/UCASCI/UCASSCF. Two gates, split by what they need.
#
# pyscf_contract — the duck-typed fcisolver contract, mechanically. PySCF has no ABC for a
# solver: every requirement is a getattr probe, a keyword-binding assumption, or an attribute
# PySCF writes onto the object, and none of them fail loudly when broken — the run just takes
# a different code path. Proves required members present; getattr-probed ones ABSENT (a stub
# there routes CASSCF into the dense CI algebra an MPS cannot do); every upstream call shape
# still binds; check_sanity silent after PySCF writes orbsym/mol; the guards (nroots > 1, RDMs
# with no retained MPS) raise BEFORE the engine is reached; both integral conventions
# normalized the right way round — CASCI hands a 4-fold-packed ERI, UCASCI hands already-dense
# blocks, and restoring the latter changes the Hamiltonian silently. Plus the assumptions about
# pyscf ITSELF that the design rests on, so an upstream change fails here with a reason.
# Needs NEITHER a CUDA device NOR a built _dmrg_qops (the extension is imported lazily, after
# every guard checked here), hence no target dependency and no PYTHONPATH: ~0.6 s, and it
# cannot be masked by a build failure.
add_test(
  NAME pyscf_contract
  COMMAND ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider
          ${CMAKE_CURRENT_SOURCE_DIR}/python/test_contract.py)
set_tests_properties(pyscf_contract PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")

# ci_to_mps — ci_to_mps.dets_to_mps, the CI wavefunction -> right-canonical MPS decomposition
# (Li 2021, Electron. Struct. 3 014001 §2.2) that feeds the reseed path its isometry chain.
# Registered separately for the same reason as pyscf_contract: pure numpy, no CUDA device and no
# built extension, so a build failure cannot mask it. ~1 s.
# What it proves, all of it silent-failure territory: the chain is RIGHT-canonical and provably
# not left-canonical (a left-canonical chain has the right shapes everywhere and would seed the
# env warm-up against a non-orthonormal basis — wrong energy, no crash); the env row index really
# is c*blockDim + r, checked element by element rather than by shape, since swapping the two
# indices leaves an isometry of the same size; bonds are sector-CONTIGUOUS and in kSiteQN order,
# which is what makes the last bond chain onto init_renorm_block's 4-state basis; and a CI vector
# that cannot terminate on those 4 states is refused instead of silently renormalized against a
# smaller block. Also gates that truncation keeps the isometry and that output is deterministic.
# And an ENERGY: a real CISD wavefunction is encoded, decoded through mps_to_fcivec and contracted
# with pyscf's own Hamiltonian, untruncated (an equality, 1.8e-15) and truncated (degrading in
# step with the discarded weight). That is not redundant with the checks above — it is the ONLY
# one that sees the Eq. 13 sign convention. Dropping that phase leaves the discarded weight, the
# amplitude reconstruction and the right-canonicality BIT-FOR-BIT identical while moving the
# energy by 1.18e-02 Ha, which test_the_energy_gate_detects_a_sign_error asserts as a negative
# control so that weakening the energy check fails the suite. The pyscf cases skip without pyscf.
add_test(
  NAME ci_to_mps
  COMMAND ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider
          ${CMAKE_CURRENT_SOURCE_DIR}/python/test_ci_to_mps.py)
set_tests_properties(ci_to_mps PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")

# pyscf_dmrgci_* — everything, including the cases that actually solve: the RDM conventions
# against pyscf's own make_rdm1s, and the N2 CAS(4,4) energy against dmrgscf's published
# reference (an independent number, not a self-comparison). Engine-driving cases self-skip
# without a CUDA device (GPU-only engine), so this stays green on a CPU-only box. The four
# make_rdm1s ATOM cases were expectedFailure against a retained-state engine defect until it was
# fixed (2026-08-05) and are now its regression gate; tests/python/SOLVED-qops-rdm-atoms.md
# records it, and repro_qops_rdm_atoms.py is the standalone diagnostic (exits 0 now).
# test_ci_seed.py is the JOIN between ci_to_mps and qops_seed — those two gate the conversion
# and the engine separately, and neither answers whether a chain pyscf produced gives the right
# energy AT SEED TIME. It needs pyscf and a device, so it is generated here, not beside
# ci_to_mps.
#
# ONE GATE PER FILE, not one for the directory (issue #20). As a single invocation this was 519 s
# of a 769 s suite, and ctest captures a test's output, so the suite printed nothing for 8.6
# minutes and was reported as a hang. CONFIGURE_DEPENDS keeps what the directory glob was chosen
# for: a new test file re-runs configure by itself, still no CMake edit. The pyscf_dmrgci_ prefix
# keeps `ctest -R pyscf_dmrgci` selecting the whole family.
#
# THREADS ARE PINNED PER FILE, and that is a fix, not tidying. Three files document being
# single-threaded because get_h1eff is not byte-reproducible under threaded BLAS (#6) and their
# cells sit near basin boundaries — but only test_noise_escape.py pins (lib.num_threads(1), module
# scope). The other two were single-threaded ONLY because pytest imports every module in the
# directory during collection, so that one pin was in force process-wide: measured, the directory
# at OMP_NUM_THREADS=4 runs pyscf at 1 thread, test_project_ladder.py alone at 4 runs at 4.
# Splitting without pinning here hands those two back the coin flip their docstrings measured (1
# failure in 5 isolated runs, 1 in 2 full-suite). MKL_NUM_THREADS too — lib.num_threads reaches
# pyscf's OpenMP, not MKL's reductions inside numpy, so the accidental pin was never complete.
file(GLOB QOPS_PYTEST_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/python/test_*.py)
# test_contract.py is pyscf_contract's alone: that gate deliberately gets no PYTHONPATH and no
# target dependency so it cannot be masked by a build failure, and a uniform gate here would hand
# it the extension and weaken the claim.
# test_ci_to_mps.py is the ci_to_mps gate's, for exactly the same reason.
list(REMOVE_ITEM QOPS_PYTEST_FILES ${CMAKE_CURRENT_SOURCE_DIR}/python/test_contract.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/python/test_ci_to_mps.py)
# The one file that must stay threaded: TestIntegralReproducibility is a live sentinel for #6
# ("if this ever starts passing, the constraint has gone away"). Pinned to 1 it would skip
# permanently and stop watching.
set(QOPS_PYTEST_THREADS4 ${CMAKE_CURRENT_SOURCE_DIR}/python/test_engine_gates.py)
foreach(f IN LISTS QOPS_PYTEST_FILES)
  get_filename_component(stem ${f} NAME_WE)
  string(REGEX REPLACE "^test_" "" stem "${stem}")
  if(f IN_LIST QOPS_PYTEST_THREADS4)
    set(qops_pytest_threads "OMP_NUM_THREADS=4")
  else()
    set(qops_pytest_threads "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
  endif()
  # --durations=5 puts the per-test cost #20 could not report into every log; -q dropped because
  # the log is only ever read on failure, where the names and counts are what help.
  add_test(NAME pyscf_dmrgci_${stem}
           COMMAND ${Python_EXECUTABLE} -m pytest -p no:cacheprovider --durations=5 ${f})
  # A file whose every case skipped reports Skipped, not green (issue #13). pytest orders its
  # summary failed, passed, skipped, ..., so "= N skipped" can only be the FIRST category when
  # nothing passed or failed; a mixed run reads "= 6 passed, 2 skipped in ...", where the count is
  # preceded by ", " and does not match. Set here, not in the block at the end of this file,
  # because the gate names are generated.
  set_tests_properties(pyscf_dmrgci_${stem} PROPERTIES
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:_dmrg_qops>;${qops_pytest_threads}"
    SKIP_REGULAR_EXPRESSION "= [0-9]+ skipped")
endforeach()

# --- MPI gates: the same sweep/OOC binaries distributed over 2 ranks. The µ-terms are
# rank-sliced with a σ-Allreduce per Davidson iteration, so the energies must still hit their
# references on EVERY rank (the launcher propagates any rank's failure). CPU-deterministic
# settings; the GPU variant falls back to the CPU executor on machines without a device. The
# root-as-user overrides are inert outside root containers.
#
# EVERY MULTI-RANK GATE GOES THROUGH python/mpi_gate.py, which is not a wrapper for its own sake:
#   - a box whose launcher does not work now SKIPS instead of going red. `mpirun` present is not
#     `mpirun` working — inside a Slurm allocation, from inside a container, OpenMPI selects its
#     Slurm RAS/PLM and dies in ras_base_allocate.c before any test code runs, and eight gates
#     failed for that with nothing to say about the engine;
#   - it bounds the run, so a DEADLOCK fails in minutes instead of sitting on ctest's 1500 s
#     default. #25 is a hang, not a crash, which is the failure mode that needs this most;
#   - it is what lets a gate ask for more than one NODE (--nodes), and say precisely why it
#     cannot have one. See the *_multinode gates below.
# The launcher still comes from CMake's own MPI discovery — the shim is told which one to use
# rather than looking for its own.
set(QOPS_MPI_ENV
    "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1")
# `--flag=value`, not `--flag value`: MPIEXEC_NUMPROC_FLAG is `-n`, and argparse reads a
# bare `-n` as another option rather than as this one's value.
set(QOPS_MPI_GATE ${Python_EXECUTABLE} -u ${CMAKE_CURRENT_SOURCE_DIR}/python/mpi_gate.py
    --launcher=${MPIEXEC_EXECUTABLE} --numproc-flag=${MPIEXEC_NUMPROC_FLAG})
add_test(NAME qops_sweep_mpi2
         COMMAND ${QOPS_MPI_GATE} --np 2 --timeout 300 --
                 $<TARGET_FILE:test_qops_sweep>
                 ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)
set_tests_properties(qops_sweep_mpi2 PROPERTIES ENVIRONMENT "${QOPS_MPI_ENV}")
add_test(NAME qops_sweep_gpu_mpi2
         COMMAND ${QOPS_MPI_GATE} --np 2 --timeout 300 --
                 $<TARGET_FILE:test_qops_sweep>
                 ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)
set_tests_properties(qops_sweep_gpu_mpi2 PROPERTIES ENVIRONMENT "DMRG_QOPS_GPU=1;${QOPS_MPI_ENV}")
# Same, but forcing the §4.1-2 comp-S DEVICE-REGION reduce (build_comp_S_facs_*_gpu_reduced +
# gpu_allreduce_region) on top of a non-CUDA-aware MPI (host-staged) — exercises the device-region
# forming/layout/reduce path in CI. In production the path is gated on qops_mpi_cuda_aware().
add_test(NAME qops_sweep_gpu_devred_mpi2
         COMMAND ${QOPS_MPI_GATE} --np 2 --timeout 300 --
                 $<TARGET_FILE:test_qops_sweep>
                 ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)
set_tests_properties(qops_sweep_gpu_devred_mpi2 PROPERTIES
    ENVIRONMENT "DMRG_QOPS_GPU=1;DMRG_QOPS_S_DEVICE_REDUCE=1;${QOPS_MPI_ENV}")
# Same, with a forming budget so small that the on-demand P/Q output regions and the comp-S region
# must be SLABBED, and — the point of this budget — the P/Q partition MIXES whole sector pairs with
# output ranges of a pair too large to fit. A mismatch between a slab's output range and what its
# entries expect corrupts the complementary operators, which shows up as an energy BELOW FCI (the
# lossless assertion above catches it; measured -2.72 vs -2.17 before the packing rule was fixed).
# The other budgets in the suite exercise only all-whole or all-range partitions.
add_test(NAME qops_sweep_gpu_slabmix_mpi2
         COMMAND ${QOPS_MPI_GATE} --np 2 --timeout 300 --
                 $<TARGET_FILE:test_qops_sweep>
                 ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)
set_tests_properties(qops_sweep_gpu_slabmix_mpi2 PROPERTIES
    ENVIRONMENT "DMRG_QOPS_GPU=1;DMRG_QOPS_S_DEVICE_REDUCE=1;DMRG_WASTACK_CHUNK=32;${QOPS_MPI_ENV}")
# OOC under MPI: every rank pages its own replica into its own (host_pid_token) scratch dir; the
# in-memory and OOC energies must stay bit-identical per rank.
add_test(NAME qops_ooc_mpi2
         COMMAND ${QOPS_MPI_GATE} --np 2 --timeout 300 --
                 $<TARGET_FILE:test_qops_ooc> ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)
set_tests_properties(qops_ooc_mpi2 PROPERTIES ENVIRONMENT "${QOPS_MPI_ENV}")

# pyscf_dmrgci_mpi2 — the PySCF interface at 2 ranks. Everything above it is C++; nothing in
# the suite drove gpu_dmrg_scf.py above one rank, which is where its distinctive failure lives:
# under the documented launch (srun -n <ranks> ... python driver.py) EVERY rank runs the whole
# script and calls mc.get_h1eff() for itself, and issue #6 established that call is not
# byte-reproducible under threaded BLAS. Ranks would then build µ-terms from different
# Hamiltonians while rank 0's Ψ/energy broadcast papers over the difference — a plausible wrong
# number, not a crash.
#
# What it proves, and why each needs the process layout: (a) the integrals ARE broadcast, tested
# adversarially — the non-root ranks are handed integrals corrupted by ~1e-3 Ha and must still
# return rank 0's energy, which fails without _sync_integrals; (b) one GPU per rank and the GPU
# actually taken, since use_gpu is an allreduce-min and ONE device-less rank demotes the WHOLE
# job to the CPU executor silently; (c) energy and RDMs bit-identical on every rank; (d) OOC +
# scratch_dir at 2 ranks; (e) CASSCF completing without deadlock, the micro-iteration path being
# the one most likely to have a rank take a different branch. Not pytest and not named test_*:
# pyscf_dmrgci globs this directory and must not collect a file that needs a launcher.
# Self-skips (exit 0) unless every rank sees its own CUDA device — the engine is GPU-only, so
# the CPU executor is not a stand-in — which keeps it green on 1-GPU and CPU-only machines.
# OMP_NUM_THREADS is deliberately 4, matching pyscf_dmrgci: the threaded-BLAS drift is the
# condition being defended against, so pinning it to 1 would test the easy case.
add_test(NAME pyscf_dmrgci_mpi2
         COMMAND ${QOPS_MPI_GATE} --np 2 --timeout 600 --
                 ${Python_EXECUTABLE} -u ${CMAKE_CURRENT_SOURCE_DIR}/python/mpi2_driver.py)
set_tests_properties(pyscf_dmrgci_mpi2 PROPERTIES
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:_dmrg_qops>;OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1")

# No separate CASSCF gate for #27. Reproducing the divergence by letting the ranks drift apart
# takes ~14 macroiterations and 5 minutes, and it is a race, so it does not belong in the suite.
# The design is the guarantee instead: rank 0 decides anything nondeterministic and broadcasts it,
# as block2 does. mpi2_driver.py section [6] checks the wrapper that enforces it is installed,
# which is what would silently go missing. DMRG_TEST_MACRO stays as a manual reproducer.

# twogpu_2rank — ONE GPU PER RANK, on a run large enough for that claim to have content.
# pyscf_dmrgci_mpi2 above gates correctness on a CAS(4,4) chosen to be fast, where the device
# pool peaks around 0.1 MiB; it can honestly say "the GPU executor was reached" and no more.
# This runs CAS(10,10) at M=400, where each rank allocates hundreds of MiB, and asserts the
# property that adding a card is supposed to buy: the working set DISTRIBUTES (~600 MiB on one
# GPU becomes ~300 MiB on each of two). The single-GPU reference is measured in-run over a
# rank-0 self-communicator rather than pinned, so it tracks the engine instead of going stale.
# Deliberately asserts NO timing: at this size the per-Davidson-iteration collectives dominate
# and fp64 on consumer Ampere is 1/64 rate, so np=2 is legitimately a shade slower than np=1
# (10.3 s vs 9.6 s measured) — gating a speedup would encode a hardware accident. Skips itself
# unless it sees >= 2 CUDA devices, so it stays green on 1-GPU and CPU-only machines.
add_test(NAME twogpu_2rank
         COMMAND ${QOPS_MPI_GATE} --np 2 --timeout 600 --
                 ${Python_EXECUTABLE} -u ${CMAKE_CURRENT_SOURCE_DIR}/python/twogpu_2rank.py)
set_tests_properties(twogpu_2rank PROPERTIES
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:_dmrg_qops>;OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1")

# nccl_masked_2rank — the OTHER way to bind one card per rank must reach the same transport
# (issue #9). twogpu_2rank above binds by ordinal, the whole node visible; this one masks with
# CUDA_VISIBLE_DEVICES=$LOCAL_RANK, which is what most launchers and container runtimes do and
# which leaves every rank's card at ordinal 0. Comparing ordinals could not tell that correct
# 1:1 binding from two ranks on one card, so the engine called it a collision and silently
# dropped NCCL: measured here as 20.8 GB/s of device collectives becoming 0.8, with a correct
# answer and no failure of any kind. Identity is now the PCI bus id, on both the C++ NCCL check
# and the Python one-GPU-per-rank preflight, and this is the only launch that distinguishes the
# two keys. Calibrated: with the ordinal key restored the gate fails on exactly the check named
# below, and exits 1. Asserts "not read as a shared card" rather than "NCCL is up" — NCCL can
# fail to init for host reasons (no CUDA IPC, a 64 MB /dev/shm) that are not a regression, and
# nccl_skip_reason() separates those, so an unwilling host skips instead of going red. Skips
# itself unless the two ranks mask to two DISTINCT cards.
add_test(NAME nccl_masked_2rank
         COMMAND ${QOPS_MPI_GATE} --np 2 --timeout 600 --
                 ${Python_EXECUTABLE} -u ${CMAKE_CURRENT_SOURCE_DIR}/python/nccl_masked_2rank.py)
set_tests_properties(nccl_masked_2rank PROPERTIES
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:_dmrg_qops>;OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1")

# --- ACROSS A NODE BOUNDARY. The two gates above and every MPI gate before them run on ONE node,
# because `mpirun -n 2` cannot do otherwise — and that is not a small gap. Both faces of #25 live
# strictly beyond the boundary: the default P/Q mode DEADLOCKS cross-node on cells that are fine
# on one node, and the run that does complete there passed every cross-rank consistency assertion
# in the suite while holding a wrong number. Neither was reachable by any gate that existed.
#
# THESE WILL USUALLY SKIP, and that is the honest outcome rather than a defeat. A cross-node
# layout has to be created from OUTSIDE the container — `srun` wraps `singularity exec`, and the
# image ships no srun — so a gate running inside the image cannot make one and says exactly that.
# What it must never do is quietly not exist, which is the state that let #25 hide.
# To arm them: ctest from a batch script (NOT under srun — nesting deadlocks) in an allocation
# with >= 2 nodes and >= 4 tasks each. tests/multinode/ is the launch that does this on a site
# where the suite itself runs in a container.
#
# THE CELL FOLLOWS THE RANK COUNT (mpi2_driver.py cell_for): at np=8 these run CAS(10,10) M=1024,
# not the CAS(4,4) the 2-rank gates use. Four orbitals over 8 ranks is fewer bonds than ranks —
# no rank owns anything, and the answer is measurably wrong there for that reason alone. The
# scaled cell also avoids CAS(8,8), which deadlocks cross-node in the default mode (#25); this
# gate is for correctness across the boundary, and the deadlock has its own reproducer.
add_test(NAME pyscf_dmrgci_multinode
         COMMAND ${QOPS_MPI_GATE} --np 8 --nodes 2 --timeout 900 --
                 ${Python_EXECUTABLE} -u ${CMAKE_CURRENT_SOURCE_DIR}/python/mpi2_driver.py)
set_tests_properties(pyscf_dmrgci_multinode PROPERTIES
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:_dmrg_qops>;OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU")

# The distribution claim, across the boundary. twogpu_2rank's bound is already np-generic —
# worst < (0.5 + 0.5/np) * solo — and its device-distinctness check is already node-scoped, so
# this needs no new assertion: it is the same gate given a layout it could never previously see.
add_test(NAME twogpu_multinode
         COMMAND ${QOPS_MPI_GATE} --np 8 --nodes 2 --timeout 900 --
                 ${Python_EXECUTABLE} -u ${CMAKE_CURRENT_SOURCE_DIR}/python/twogpu_2rank.py)
set_tests_properties(twogpu_multinode PROPERTIES
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:_dmrg_qops>;OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU")

# (the SKIP_REGULAR_EXPRESSION for every self-skipping gate is at the end of this file, where all
# of them exist)

# Mode A (stored P/Q, DMRG_QOPS_PQ_STORED=1): the GPU grow renormalizes P/Q recursively instead
# of forming them on demand. Gate the mode serially and distributed (H4 = FCI either way).
add_test(NAME qops_sweep_gpu_modeA COMMAND test_qops_sweep
         ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)
set_tests_properties(qops_sweep_gpu_modeA PROPERTIES
    ENVIRONMENT "DMRG_QOPS_PQ_STORED=1;DMRG_QOPS_GPU=1;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
add_test(NAME qops_sweep_gpu_modeA_mpi2
         COMMAND ${QOPS_MPI_GATE} --np 2 --timeout 300 --
                 $<TARGET_FILE:test_qops_sweep>
                 ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635)
set_tests_properties(qops_sweep_gpu_modeA_mpi2 PROPERTIES
    ENVIRONMENT "DMRG_QOPS_PQ_STORED=1;DMRG_QOPS_GPU=1;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1")

# Mode-A OOC round-trip: the recursively-grown P/Q are serialized/paged with the block —
# in-memory and OOC energies must stay bit-identical (CPU, deterministic).
add_test(NAME qops_ooc_modeA COMMAND test_qops_ooc
         ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump)
set_tests_properties(qops_ooc_modeA PROPERTIES
    ENVIRONMENT "DMRG_QOPS_PQ_STORED=1;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")

# Pin BLAS to one thread for the qops tests that run the complementary-operator matvec / a sweep. The matvec
# accumulates with beta=1 into shared C, which is only correct with single-thread BLAS
# (matrix.hpp); under the devcontainer's OMP_NUM_THREADS=4, MKL would parallelise the batched
# GEMM's items and intermittently corrupt the result. qops has no OpenMP of its own, so this just
# removes unwanted MKL threading (it does not touch the container's OMP setting). qops_sweep_gpu is
# pinned above (with DMRG_QOPS_GPU); qops_bsmatvec/qops_gpu pin in their own main().
set_tests_properties(
  qops_matvec_h2 qops_matvec_h4 qops_factorized_h2 qops_factorized_h4
  qops_truncate qops_sweep qops_bsmatvec_h4 qops_dotblocks
  PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")

# Report every self-skipping gate HONESTLY (issue #13). All of these exit 0 when the hardware they
# need is absent, so ctest counted green rows for runs that measured nothing and still printed
# "100% tests passed" — the difference between a suite that is green and one that is green *because
# nothing ran*. SKIP_REGULAR_EXPRESSION leaves the skip mechanics alone: the row becomes ***Skipped
# and ctest lists it under "The following tests did not run". Three families, now saying the same
# thing:
#
#   - the two Python launcher gates, which need >= 2 CUDA devices (already had the marker);
#   - the GPU-only C++ tests, whose markers read "SKIP (no CUDA device)" and, in test_cuda_gemm,
#     carried no marker at all;
#   - the six DMRG_QOPS_GPU=1 sweep variants, which did not skip AT ALL. They took the engine's CPU
#     fallback, matched the reference energy and passed, so the gates that exist to prove the device
#     path went green on machines that never ran it. test_qops_sweep now checks for a device when
#     the environment asked for one.
#
# Safe against false positives: "SKIP:" is printed only on the skip paths, never during a real run.
# NOT the qops_ooc* gates, despite sharing the pattern — test_qops_ooc unsets DMRG_QOPS_GPU in its
# own main(), so it is a CPU determinism gate by construction with no device claim to break.
#
# A FOURTH FAMILY, added with mpi_gate.py: every multi-rank gate can now skip for a LAUNCHER
# reason as well as a hardware one — no usable mpirun, or (for the *_multinode pair) no second
# node in the allocation. That is why qops_sweep_mpi2 and qops_ooc_mpi2 appear here for the first
# time: they had no self-skip of their own to declare, and now they do.
set_tests_properties(
  pyscf_dmrgci_mpi2 twogpu_2rank nccl_masked_2rank
  pyscf_dmrgci_multinode twogpu_multinode
  qops_sweep_mpi2 qops_ooc_mpi2
  qops_gpu qops_gpu_renorm qops_gpu_renorm_oddl cuda_gemm cuda_resident
  qops_sweep_gpu qops_sweep_gpu_rolling qops_sweep_gpu_mpi2 qops_sweep_gpu_devred_mpi2
  qops_sweep_gpu_slabmix_mpi2 qops_sweep_gpu_modeA qops_sweep_gpu_modeA_mpi2
  PROPERTIES SKIP_REGULAR_EXPRESSION "SKIP:")
