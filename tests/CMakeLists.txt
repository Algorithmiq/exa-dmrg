# C++ smoke test (trivial, no framework).
add_executable(test_core test_core.cpp)
target_link_libraries(test_core PRIVATE compop)
add_test(NAME core_smoke COMMAND test_core)

# FCIDUMP reader test (hand-written tiny fixture).
add_executable(test_fcidump test_fcidump.cpp)
target_link_libraries(test_fcidump PRIVATE compop)
add_test(
  NAME fcidump
  COMMAND
    test_fcidump ${CMAKE_CURRENT_SOURCE_DIR}/data/tiny.fcidump
)

# FCIDUMP reader test against a real PySCF-written file (H2/STO-3G).
add_executable(test_fcidump_pyscf test_fcidump_pyscf.cpp)
target_link_libraries(test_fcidump_pyscf PRIVATE compop)
add_test(
  NAME fcidump_pyscf
  COMMAND
    test_fcidump_pyscf ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump
)

# SZ quantum-number test (header-only type).
add_executable(test_quantum_number test_quantum_number.cpp)
target_link_libraries(test_quantum_number PRIVATE compop)
add_test(NAME quantum_number COMMAND test_quantum_number)

# Wigner symbols and the recoupling scalars vs the Python oracle's exact values.
add_executable(test_wigner test_wigner.cpp)
target_link_libraries(test_wigner PRIVATE compop)
add_test(NAME wigner COMMAND test_wigner)
set_tests_properties(
  wigner
  PROPERTIES
    ENVIRONMENT
      GPU_DMRG_SU2_REF_DIR=${CMAKE_CURRENT_SOURCE_DIR}/data/su2_ref
)

# The session in SU(2) mode: retained state, on-demand observables/RDMs, project/restart, the
# Abelian-only contracts refused, and the serializer's mode byte.
add_executable(test_compop_su2_session test_compop_su2_session.cpp)
target_link_libraries(test_compop_su2_session PRIVATE compop)
add_test(
  NAME compop_su2_session
  COMMAND
    test_compop_su2_session ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    -2.166387448635
)
set_tests_properties(
  compop_su2_session
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)

# SU(2) RDMs through the uncoupled U(1) pass, vs the U(1) engine's RDMs of the same states.
add_executable(test_compop_su2_rdm test_compop_su2_rdm.cpp)
target_link_libraries(test_compop_su2_rdm PRIVATE compop)
add_test(
  NAME compop_su2_rdm
  COMMAND
    test_compop_su2_rdm ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)
set_tests_properties(
  compop_su2_rdm
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)

# The block-sparse uncoupling of SU(2) blocks vs the dense one, bit for bit.
add_executable(test_compop_uncouple test_compop_uncouple.cpp)
target_link_libraries(test_compop_uncouple PRIVATE compop)
add_test(
  NAME compop_uncouple
  COMMAND
    test_compop_uncouple ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)
set_tests_properties(
  compop_uncouple
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)

# The SU(2) sweep (lossless and truncated) vs the U(1) engine on the same integrals.
add_executable(test_compop_su2_sweep test_compop_su2_sweep.cpp)
target_link_libraries(test_compop_su2_sweep PRIVATE compop)
add_test(
  NAME compop_su2_sweep
  COMMAND
    test_compop_su2_sweep ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    -2.166387448635 ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)

# The SU(2) two-site Hamiltonian (term list + apply) vs the oracle's bond spectra.
add_executable(test_compop_su2_matvec test_compop_su2_matvec.cpp)
target_link_libraries(test_compop_su2_matvec PRIVATE compop)
add_test(
  NAME compop_su2_matvec
  COMMAND
    test_compop_su2_matvec ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)
set_tests_properties(
  compop_su2_matvec
  PROPERTIES
    ENVIRONMENT
      GPU_DMRG_SU2_REF_DIR=${CMAKE_CURRENT_SOURCE_DIR}/data/su2_ref
)

# The spin-adapted matvec as a device plan: host replay == apply_su2; executor == replay and
# device Davidson == host Davidson when a device is present (skips those parts otherwise).
add_executable(test_compop_su2_plan test_compop_su2_plan.cpp)
target_link_libraries(test_compop_su2_plan PRIVATE compop)
add_test(
  NAME compop_su2_plan
  COMMAND
    test_compop_su2_plan ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)
set_tests_properties(
  compop_su2_plan
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)

# The SU(2) complementary operators on the shared forming route (P'/Q' by W·Astack, S' by the comp-S
# region) against the host oracles, per block; the device part skips without a device.
add_executable(test_compop_su2_form test_compop_su2_form.cpp)
target_link_libraries(test_compop_su2_form PRIVATE compop)
target_include_directories(
  test_compop_su2_form
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src
) # the S' recipe oracle
add_test(
  NAME compop_su2_form
  COMMAND
    test_compop_su2_form ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)
set_tests_properties(
  compop_su2_form
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)

# The shared grow in SU(2) mode (on the device when present, else the host) equals the host oracle
# grow_su2, lossless and through a converged sweep's retained isometries; above one rank (the MPI
# gates below) each A^k/B^k and S' is compared on the rank that keeps it.
add_executable(test_compop_su2_grow_dist test_compop_su2_grow_dist.cpp)
target_link_libraries(test_compop_su2_grow_dist PRIVATE compop)
add_test(
  NAME compop_su2_grow_dist
  COMMAND
    test_compop_su2_grow_dist
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)
set_tests_properties(
  compop_su2_grow_dist
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)

# The SU(2) block Hamiltonian carries the physical energies: its (N, S) spectra, each counted 2S+1
# times, equal the U(1) block's (N, 2Sz) spectra of the same orbitals.
add_executable(test_compop_su2_blockh test_compop_su2_blockh.cpp)
target_link_libraries(test_compop_su2_blockh PRIVATE compop)
add_test(
  NAME compop_su2_blockh
  COMMAND
    test_compop_su2_blockh
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)

# The SU(2) growth step (normal operators) vs the oracle's exact two-orbital block.
add_executable(test_compop_su2_grow test_compop_su2_grow.cpp)
target_link_libraries(test_compop_su2_grow PRIVATE compop)
add_test(
  NAME compop_su2_grow
  COMMAND
    test_compop_su2_grow ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)
set_tests_properties(
  compop_su2_grow
  PROPERTIES
    ENVIRONMENT
      GPU_DMRG_SU2_REF_DIR=${CMAKE_CURRENT_SOURCE_DIR}/data/su2_ref
)

# The SU(2) single-orbital block vs the oracle's reduced (folded) operators.
add_executable(test_compop_su2_init test_compop_su2_init.cpp)
target_link_libraries(test_compop_su2_init PRIVATE compop)
add_test(
  NAME compop_su2_init
  COMMAND
    test_compop_su2_init ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)
set_tests_properties(
  compop_su2_init
  PROPERTIES
    ENVIRONMENT
      GPU_DMRG_SU2_REF_DIR=${CMAKE_CURRENT_SOURCE_DIR}/data/su2_ref
)

# The SU(2) mode switch: refused for UHF integrals, loud (never silent U(1)) in the engine, restored.
add_executable(test_compop_su2_mode test_compop_su2_mode.cpp)
target_link_libraries(test_compop_su2_mode PRIVATE compop)
add_test(
  NAME compop_su2_mode
  COMMAND
    test_compop_su2_mode ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)

# The centre site's reduced operator table vs the oracle.
add_executable(test_site_su2 test_site_su2.cpp)
target_link_libraries(test_site_su2 PRIVATE compop)
add_test(
  NAME site_su2
  COMMAND
    test_site_su2 ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)
set_tests_properties(
  site_su2
  PROPERTIES
    ENVIRONMENT
      GPU_DMRG_SU2_REF_DIR=${CMAKE_CURRENT_SOURCE_DIR}/data/su2_ref
)

# Coupled basis + Wigner-Eckart reduction of an explicit block, vs the Python oracle's tables.
add_executable(test_compop_su2_reduce test_compop_su2_reduce.cpp)
target_link_libraries(test_compop_su2_reduce PRIVATE compop)
add_test(
  NAME compop_su2_reduce
  COMMAND
    test_compop_su2_reduce ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)
set_tests_properties(
  compop_su2_reduce
  PROPERTIES
    ENVIRONMENT
      GPU_DMRG_SU2_REF_DIR=${CMAKE_CURRENT_SOURCE_DIR}/data/su2_ref
)

# Dot-extended basis table: the U(1) flat layout, and the SU(2) multiplet counts vs the oracle.
add_executable(test_coupled test_coupled.cpp)
target_link_libraries(test_coupled PRIVATE compop)
add_test(NAME coupled COMMAND test_coupled)
set_tests_properties(
  coupled
  PROPERTIES
    ENVIRONMENT
      GPU_DMRG_SU2_REF_DIR=${CMAKE_CURRENT_SOURCE_DIR}/data/su2_ref
)

# Symmetry seam: the Abelian U(1) rules, and the SU(2) branches.
add_executable(test_symmetry test_symmetry.cpp)
target_link_libraries(test_symmetry PRIVATE compop)
add_test(NAME symmetry COMMAND test_symmetry)

# Block-sparse tensor layer (DenseMatrix, Basis, BlockMatrix).
add_executable(test_block_matrix test_block_matrix.cpp)
target_link_libraries(test_block_matrix PRIVATE compop)
add_test(NAME block_matrix COMMAND test_block_matrix)

# Stable operand identities: family codes, block generations, operand ids and their hash.
add_executable(test_operand_id test_operand_id.cpp)
target_link_libraries(test_operand_id PRIVATE compop)
add_test(NAME operand_id COMMAND test_operand_id)

# Operand identities through moves, copies, stubs, the pager and its A/B spill, rebuilds and truncation.
add_executable(test_operand_stability test_operand_stability.cpp)
target_link_libraries(test_operand_stability PRIVATE compop)
add_test(
  NAME operand_stability
  COMMAND
    test_operand_stability ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)

# Single-site states and second-quantized operators (fermion algebra).
add_executable(test_site test_site.cpp)
target_link_libraries(test_site PRIVATE compop)
add_test(NAME site COMMAND test_site)

# Dense symmetric eigensolver (LAPACK wrapper).
add_executable(test_linalg test_linalg.cpp)
target_link_libraries(test_linalg PRIVATE compop)
add_test(NAME linalg COMMAND test_linalg)

# Full many-body Hamiltonian vs PySCF FCI (validates integrals + fermion signs).
add_executable(test_full_hamiltonian test_full_hamiltonian.cpp)
target_link_libraries(test_full_hamiltonian PRIVATE compop)
add_test(
  NAME full_hamiltonian
  COMMAND
    test_full_hamiltonian ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump
    -1.137283834489 ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    -2.166387448635
)

# Explicit operator construction (JW signs, integrals, block H) vs second quantization + FCI.
add_executable(test_compop_ops test_compop_ops.cpp)
target_link_libraries(test_compop_ops PRIVATE compop)
add_test(
  NAME compop_ops
  COMMAND
    test_compop_ops ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    -2.166387448635
)

# Factorized complementary-operator H (NC partition) reconstructs
# the true many-body H on an L|R split (validates S,P,Q, the µ-enumeration and all
# fermion signs). Checked on H2 and H4.
add_executable(test_compop_factorized test_compop_factorized.cpp)
target_link_libraries(test_compop_factorized PRIVATE compop)
add_test(
  NAME compop_factorized_h2
  COMMAND
    test_compop_factorized ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump
)
add_test(
  NAME compop_factorized_h4
  COMMAND
    test_compop_factorized ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)

# Blocking recursion (grow_block) reproduces explicit operators +
# FCI, validating the tensor-product + Jordan-Wigner step of renormalization.
add_executable(test_compop_block test_compop_block.cpp)
target_link_libraries(test_compop_block PRIVATE compop)
add_test(
  NAME compop_block
  COMMAND
    test_compop_block ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    -2.166387448635
)

# Matvec kernel: factorized H_eff·Ψ == H_full·Ψ (the contraction the batched/GPU matvec runs),
# on H2 and H4.
add_executable(test_compop_matvec test_compop_matvec.cpp)
target_link_libraries(test_compop_matvec PRIVATE compop)
add_test(
  NAME compop_matvec_h2
  COMMAND
    test_compop_matvec ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump
    -1.137283834489
)
add_test(
  NAME compop_matvec_h4
  COMMAND
    test_compop_matvec ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    -2.166387448635
)

# Renormalization recursion: complementary P,Q updated from stored
# block operators + new site (KY09 Eq.27-style) reproduce explicit comp_P/comp_Q
# (lossless C=I) — validates the recursion term enumeration + signs.
add_executable(test_compop_renorm test_compop_renorm.cpp)
target_link_libraries(test_compop_renorm PRIVATE compop)
add_test(
  NAME compop_renorm
  COMMAND
    test_compop_renorm ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)

# Left growth: grow_renorm_left reproduces explicit operators.
add_executable(test_compop_renorm_left test_compop_renorm_left.cpp)
target_link_libraries(test_compop_renorm_left PRIVATE compop)
add_test(
  NAME compop_renorm_left
  COMMAND
    test_compop_renorm_left ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)

# Truncated renormalization end-to-end: grow_renorm blocks
# (lossless + density-matrix-truncated) -> RenormBlock matvec -> Lanczos == FCI.
add_executable(test_compop_truncate test_compop_truncate.cpp)
target_link_libraries(test_compop_truncate PRIVATE compop)
add_test(
  NAME compop_truncate
  COMMAND
    test_compop_truncate ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    -2.166387448635
)

# compop engine (sweep driver): two-site finite DMRG sweep == FCI (lossless bond).
add_executable(test_compop_sweep test_compop_sweep.cpp)
target_link_libraries(test_compop_sweep PRIVATE compop)
add_test(
  NAME compop_sweep
  COMMAND
    test_compop_sweep ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    -2.166387448635
)

# The 2D grid: a setting it cannot honour stops the run with the reason, one column is the 1D run
# bit for bit, two columns and the default ones reach FCI, and at an even rank count the sums and
# gathers on the rows and columns (host and device) equal the ones taken over every rank. The P/Q
# and comp-S forming of the columns and the 1D P/Q reduce-scatter onto the owners equal the 1D
# forming at roundoff (H4 lossless, N2 at M = 160) and within the band (N2 at M = 64), also with
# small slabs and, for the comp-S, with every key split. The multi-rank runs are
# compop_dist2d_mpi2 (1 x 2) and compop_dist2d_np4 (2 x 2 and 1 x 4).
add_executable(test_compop_dist2d test_compop_dist2d.cpp)
target_link_libraries(test_compop_dist2d PRIVATE compop)
add_test(
  NAME compop_dist2d
  COMMAND
    test_compop_dist2d ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    -2.166387448635 ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
set_tests_properties(
  compop_dist2d
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
    LABELS
      long
)

# Measurement pass (session post-run observables): the converged sector states are exact Ŝ²
# eigenstates at lossless bond dimension — singlet sector → 0, triplet sector → 2 — the
# single-orbital entropies obey their invariants, and the discarded weight is gated at both
# ends (lossless → 0, truncated → positive). In-RAM and OOC retention paths. Truncated N2 states
# (U(1), SU(2) with S = 0 and S > 0) pass the measurement sweep without truncation.
add_executable(test_compop_measure test_compop_measure.cpp)
target_link_libraries(test_compop_measure PRIVATE compop)
add_test(
  NAME compop_measure
  COMMAND
    test_compop_measure ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
# RDMs + mutual information (session rdm pass): 1-/2-RDM anchors + sum rules + energy
# reconstruction, spatial MI vs the mode-reordering partial-trace truth (== Block2), pure-state
# identities on H2; in-RAM + OOC retention, project cache invalidation. The Li/def2-SVP CAS(5,3)
# case is the degenerate-atom gate: an all-lossless open-shell run whose cold start can converge
# onto an excited state (E right, retained state — and hence the RDMs — wrong).
add_executable(test_compop_rdm test_compop_rdm.cpp)
target_link_libraries(test_compop_rdm PRIVATE compop)
add_test(
  NAME compop_rdm
  COMMAND
    test_compop_rdm ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h2_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/beh2_631g_cas44.fcidump
)
# The same RDMs on the device path (grouped sandwich on the GPU, gpu + out-of-core + A/B offload),
# every element cross-checked against the per-element reference, once with the automatic batch
# budget and once with a 1 MB budget so the batch boundaries are exercised. Skips without CUDA.
add_executable(test_compop_rdm_gpu test_compop_rdm_gpu.cpp)
target_link_libraries(test_compop_rdm_gpu PRIVATE compop)
add_test(
  NAME compop_rdm_gpu
  COMMAND
    test_compop_rdm_gpu ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)
# The S-split placement: parts tile every key, keep its cost, fill the least loaded ranks first.
add_executable(test_compop_s_split test_compop_s_split.cpp)
target_link_libraries(test_compop_s_split PRIVATE compop)
add_test(NAME compop_s_split COMMAND test_compop_s_split)
# Energy-convergence criterion (e_conv): early stop at the reference energy with the measurement
# pass finished, an unreachable criterion exhausts n_sweeps (warning path), and the session
# retains the early-stopped state correctly.
add_executable(test_compop_conv test_compop_conv.cpp)
target_link_libraries(test_compop_conv PRIVATE compop)
add_test(
  NAME compop_conv
  COMMAND
    test_compop_conv ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
# Bond-dimension projection (session project): down-projection is variational with positive dw
# and lands near a direct truncated run; projecting back up recovers FCI; measurements work on
# the projected state; both resume directions + both retention paths.
add_executable(test_compop_project test_compop_project.cpp)
target_link_libraries(test_compop_project PRIVATE compop)
add_test(
  NAME compop_project
  COMMAND
    test_compop_project ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
# MPS restart (session restart): the blocks are rebuilt against a new Hamiltonian while the
# retained isometries are reused as the warm-up seed — the CASSCF macroiteration path, and the
# trial-MPS primitive an external import lands on. Oracle: the exact energy is invariant under an
# orthogonal orbital rotation, so on lossless H4 cold(rotated) == trial(rotated) == FCI. Truncated
# N2 then gates what invariance cannot: one trial sweep recovers a converged energy (the rebuild
# is the same state), a restart is never worse than what it resumes from, and a trial start
# changes only
# how fast a run converges, not where. Both retention paths + the guard rails.
add_executable(test_compop_restart test_compop_restart.cpp)
target_link_libraries(test_compop_restart PRIVATE compop)
# M=96 / 12 sweeps for the truncated N2 half: below that the two-site sweep traps in a non-global
# fixed point and cold vs trial measures the trapping, not the restart — 1.7e-02 apart at M=24,
# 1.3e-04 at M=48, 2e-11 at M=96. The binary asserts convergence rather than assuming it, so a
# failure here reports "did not converge" instead of a misleading energy gap.
add_test(
  NAME compop_restart
  COMMAND
    test_compop_restart ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump 96 12
)
set_tests_properties(
  compop_restart
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)
# Orbital reordering: the Fiedler order and the integral permutation, and a reordered session as
# the unreordered one on integrals permuted by hand — energy, RDMs, entropies, mutual information
# and <S^2> moved back to the caller's order to the bit, U(1), unrestricted and SU(2).
add_executable(test_compop_reorder test_compop_reorder.cpp)
target_link_libraries(test_compop_reorder PRIVATE compop)
add_test(
  NAME compop_reorder
  COMMAND
    test_compop_reorder ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)
set_tests_properties(
  compop_reorder
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)
# Trial MPS (session export_isometries/trial_mps): a right-canonical MPS built outside the engine
# becomes the warm-up's isometries — the landing site for the CI/CISD starting guess that
# gpu_dmrg.state.ci produces. Oracle: restart(). Both routes trial start the driver with the
# same isometries, one passing the BlockC through and one round-tripping it via dense + QNs, and
# compop_blockc already proves that round trip bit-identical — so the gate is equality, no
# tolerance. A tolerance would hide precisely the failures that matter here (a permuted sector
# list, a mislabelled kept state) since they move the energy by less than any convergence
# threshold while corrupting the basis. Also gates the validation, including the negative control
# for sector purity: an orthogonal mixing of two kept states from different sectors leaves the
# isometries normalized, orthonormal, sector-ordered, correctly labelled and even dominant-row
# identical — so blockc_from_dense's QN inference cannot see it — and the test asserts both that
# it is rejected and that disarming the check changes the energy.
add_executable(test_compop_trial test_compop_trial.cpp)
target_link_libraries(test_compop_trial PRIVATE compop)
add_test(
  NAME compop_trial
  COMMAND
    test_compop_trial ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump 24 3
)
set_tests_properties(
  compop_trial
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)
# Same sweep through the device-resident GpuComp path (COMPOP_GPU). On a machine without a GPU
# the gate falls back to the CPU CompMatvec, so this stays green everywhere; on a GPU it exercises
# the wired end-to-end path (H4 = FCI).
add_test(
  NAME compop_sweep_gpu
  COMMAND
    test_compop_sweep ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    -2.166387448635
)
set_tests_properties(
  compop_sweep_gpu
  PROPERTIES
    ENVIRONMENT
      "COMPOP_GPU=1;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)
# Same GPU sweep with rolling forming forced (COMPOP_FORM_RESIDENT=0) — small systems always
# fit resident, so without this the rolling-mode plan machinery (the per-chunk cform build + its
# parallel scatter) is never exercised locally. Bit-identical energy to resident mode (rolling only
# changes the forming schedule/VRAM, not the math). OMP threads left free so the parallel cform
# scatter runs multi-threaded here.
add_test(
  NAME compop_sweep_gpu_rolling
  COMMAND
    test_compop_sweep ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    -2.166387448635
)
set_tests_properties(
  compop_sweep_gpu_rolling
  PROPERTIES
    ENVIRONMENT
      "COMPOP_GPU=1;COMPOP_FORM_RESIDENT=0"
)
# BlockVec block-sparse wavefunction type: round-trip vs dense + sector dot/axpy/norm match dense.
add_executable(test_compop_blockvec test_compop_blockvec.cpp)
target_link_libraries(test_compop_blockvec PRIVATE compop)
# H4 lossless: a fully-populated target sector (real ~7x compression). N2: broad multi-sector
# coverage for the round-trip/ops exactness (capped blocks → thin fill, but the type stays exact).
add_test(
  NAME compop_blockvec
  COMMAND
    test_compop_blockvec ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)
add_test(
  NAME compop_blockvec_n2
  COMMAND
    test_compop_blockvec ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)

# Block-sparse matvec apply_bs == dense apply.
add_executable(
  test_compop_bsmatvec
  test_compop_bsmatvec.cpp
  heff_dense_oracle.cpp
)
target_link_libraries(test_compop_bsmatvec PRIVATE compop)
add_test(
  NAME compop_bsmatvec
  COMMAND
    test_compop_bsmatvec ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
add_test(
  NAME compop_bsmatvec_h4
  COMMAND
    test_compop_bsmatvec ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)

# BlockC truncation-matrix round-trip.
add_executable(test_compop_blockc test_compop_blockc.cpp)
target_link_libraries(test_compop_blockc PRIVATE compop)
add_test(
  NAME compop_blockc
  COMMAND
    test_compop_blockc ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)

# Block-sparse predict == dense predict.
add_executable(test_compop_predict_bs test_compop_predict_bs.cpp)
target_link_libraries(test_compop_predict_bs PRIVATE compop)
add_test(
  NAME compop_predict_bs
  COMMAND
    test_compop_predict_bs ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)

# Block-sparse renormalization grow_renorm_bs / grow_renorm_left_bs (Cᵀ O C via bs_matmul, no
# dense projection) == dense grow_renorm bit-for-bit.
add_executable(test_compop_grow_bs test_compop_grow_bs.cpp)
target_link_libraries(test_compop_grow_bs PRIVATE compop)
add_test(
  NAME compop_grow_bs
  COMMAND
    test_compop_grow_bs ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)

# The host grow from the forming recipes == the dense grow, per operator family and along whole
# chains, and == the GPU grow when a device is present.
add_executable(test_compop_grow_recipe test_compop_grow_recipe.cpp)
target_link_libraries(test_compop_grow_recipe PRIVATE compop)
add_test(
  NAME compop_grow_recipe
  COMMAND
    test_compop_grow_recipe ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
set_tests_properties(
  compop_grow_recipe
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)

# Block-sparse decimation decimate_sys_bs / decimate_env_bs (per-sector ρ + per-sector eigh →
# BlockC, no dense ρ, no dense C) == blockc_from_dense(sector_vecs(density_*)) bit-for-bit.
add_executable(test_compop_decimate_bs test_compop_decimate_bs.cpp)
target_link_libraries(test_compop_decimate_bs PRIVATE compop)
add_test(
  NAME compop_decimate_bs
  COMMAND
    test_compop_decimate_bs ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)

# Out-of-core serialization: write_renorm_block / read_renorm_block round-trip a block-sparse
# renormalized block bit-for-bit through a binary stream (what paging blocks to disk rests on, so
# that peak RAM is O(1-2 bonds) instead of O(K bonds)).
add_executable(test_compop_serialize test_compop_serialize.cpp)
target_link_libraries(test_compop_serialize PRIVATE compop)
add_test(
  NAME compop_serialize
  COMMAND
    test_compop_serialize ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)

# Out-of-core sweep: a full DMRG with COMPOP_OOC=1 (blocks paged to disk, O(1-bond) sliding
# window) == the in-memory path bit-for-bit, run deterministically.
add_executable(test_compop_ooc test_compop_ooc.cpp)
target_link_libraries(test_compop_ooc PRIVATE compop)
add_test(
  NAME compop_ooc
  COMMAND
    test_compop_ooc ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)

# compop UHF: degenerate UHF (alpha=beta) reproduces the restricted energy bit-for-bit (the spin-aware
# accessor + threading plumbing). Real spin-pairing is checked vs FCI in examples/compop/uhf_check.py.
add_executable(test_compop_uhf test_compop_uhf.cpp)
target_link_libraries(test_compop_uhf PRIVATE compop)
add_test(
  NAME compop_uhf
  COMMAND
    test_compop_uhf ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)

# Non-finite values in the device matvec are named: the Davidson stops on a non-finite projection,
# and the nan_check audit names a non-finite operand at construction and traces a non-finite σ.
add_executable(test_compop_nan_audit test_compop_nan_audit.cpp)
target_link_libraries(test_compop_nan_audit PRIVATE compop)
add_test(
  NAME compop_nan_audit
  COMMAND
    test_compop_nan_audit ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
set_tests_properties(
  compop_nan_audit
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)

# The S split's term cost: the GEMM flops the U(1) and SU(2) expanders emit, per term and per part.
add_executable(test_compop_term_cost test_compop_term_cost.cpp)
target_link_libraries(test_compop_term_cost PRIVATE compop)
add_test(
  NAME compop_term_cost
  COMMAND
    test_compop_term_cost ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)
set_tests_properties(
  compop_term_cost
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)
# The matvec plan's term chunking: exact under every U/V budget, and every chunk within it
# (a run of terms that write no stage-1 intermediate still closes its chunk on the V extent).
add_executable(test_compop_plan_chunks test_compop_plan_chunks.cpp)
target_link_libraries(test_compop_plan_chunks PRIVATE compop)
add_test(
  NAME compop_plan_chunks
  COMMAND
    test_compop_plan_chunks ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
set_tests_properties(
  compop_plan_chunks
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)

# The host matvec (the compiled plan, the comp shells formed on the host) == the map-based apply_bs
# at every bond, 1e-12 relative: N2/STO-3G with the blocks capped, H4/STO-3G lossless.
add_executable(test_compop_host_plan test_compop_host_plan.cpp)
target_link_libraries(test_compop_host_plan PRIVATE compop)
add_test(
  NAME compop_host_plan
  COMMAND
    test_compop_host_plan ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump 32
)
add_test(
  NAME compop_host_plan_h4
  COMMAND
    test_compop_host_plan ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump 0
)
set_tests_properties(
  compop_host_plan
  compop_host_plan_h4
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)

# The Davidson over the host space == over the device space on fixed bond eigenproblems (U(1) N2,
# SU(2) H4 and Li): eigenvalues 1e-10, |<ψ|ψ'>| ≥ 1 − 1e-10; the host one also vs dense. The _full
# variant (label long) takes every N2 bond, the middle ones being the costly ones.
add_executable(test_compop_davidson_spaces test_compop_davidson_spaces.cpp)
target_link_libraries(test_compop_davidson_spaces PRIVATE compop)
foreach(variant "" "_full")
  set(full_arg "")
  if(variant STREQUAL "_full")
    set(full_arg --full)
  endif()
  add_test(
    NAME compop_davidson_spaces${variant}
    COMMAND
      test_compop_davidson_spaces
      ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
      ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
      ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump ${full_arg}
  )
  set_tests_properties(
    compop_davidson_spaces${variant}
    PROPERTIES
      ENVIRONMENT
        "OMP_NUM_THREADS=2"
  )
endforeach()
set_tests_properties(
  compop_davidson_spaces_full
  PROPERTIES
    LABELS
      long
)

# The interfaces for several roots of one target sector: the block apply equals the apply column by
# column, a state block checks the weights of its roots, and the wide layout of a columns packs
# losslessly and turns the stage GEMMs over a block into one GEMM each, 1e-14 relative; the RDM sink
# keeps root pairs apart, an MPS holds roots over one chain, and the convergence monitor reads the
# roots of the bond with the lowest averaged energy.
add_executable(test_compop_roots test_compop_roots.cpp)
target_link_libraries(test_compop_roots PRIVATE compop)
# the convergence monitor is private to the engine
target_include_directories(test_compop_roots PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_test(NAME compop_roots COMMAND test_compop_roots)
set_tests_properties(
  compop_roots
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)

# The executors apply a = 1..10 columns in one pass as the column loop does (1e-13 relative, a = 1
# bit for bit), in the column layouts of one and of two ranks, host and device, on U(1) and SU(2)
# bond plans of one U/V chunk and of many; once with resident and once with rolling forming. The
# _full variants (label long) add the costly middle N2 bond.
add_executable(test_compop_wide_apply test_compop_wide_apply.cpp)
target_link_libraries(test_compop_wide_apply PRIVATE compop)
foreach(variant "" "_full")
  set(full_arg "")
  if(variant STREQUAL "_full")
    set(full_arg --full)
  endif()
  foreach(forming "" "_rolling")
    set(name compop_wide_apply${forming}${variant})
    add_test(
      NAME ${name}
      COMMAND
        test_compop_wide_apply ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
        ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
        ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump ${full_arg}
    )
    if(forming STREQUAL "_rolling")
      set_tests_properties(
        ${name}
        PROPERTIES
          ENVIRONMENT
            "OMP_NUM_THREADS=2;COMPOP_FORM_RESIDENT=0;COMPOP_FORM_CHUNK_DOUBLES=20000"
      )
    else()
      set_tests_properties(
        ${name}
        PROPERTIES
          ENVIRONMENT
            "OMP_NUM_THREADS=2"
      )
    endif()
  endforeach()
endforeach()
set_tests_properties(
  compop_wide_apply_full
  compop_wide_apply_rolling_full
  PROPERTIES
    LABELS
      long
)

# The device-resident GpuComp executor == CPU CompMatvec to FP64 roundoff (<1e-10) on real bonds.
# Skips itself when no CUDA device is present.
add_executable(test_compop_gpu test_compop_gpu.cpp)
target_link_libraries(test_compop_gpu PRIVATE compop)
add_test(
  NAME compop_gpu
  COMMAND
    test_compop_gpu ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)

# The GPU grow (fused form + project) against the CPU grow, and the device S/H formers against the
# host factor builds.
add_executable(test_compop_gpu_renorm test_compop_gpu_renorm.cpp)
target_link_libraries(test_compop_gpu_renorm PRIVATE compop)
add_test(
  NAME compop_gpu_renorm
  COMMAND
    test_compop_gpu_renorm ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)

# Complementary-operator forming form_comp_P/Q (P,Q as a linear combination of the stored A,B —
# complementary-operator Eqs 22-24) == the recursion-grown X.P/X.Q, sys + env. CPU.
add_executable(test_compop_form_comp test_compop_form_comp.cpp)
target_link_libraries(test_compop_form_comp PRIVATE compop)
add_test(
  NAME compop_form_comp
  COMMAND
    test_compop_form_comp ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)

# Dot-transfer-block construction (no 4M materialization) reassembles exactly to grow_renorm.
add_executable(
  test_compop_dotblocks
  test_compop_dotblocks.cpp
  heff_dense_oracle.cpp
)
target_link_libraries(test_compop_dotblocks PRIVATE compop)
add_test(
  NAME compop_dotblocks
  COMMAND
    test_compop_dotblocks ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)

# Block-sparse operator storage: to_blocksparse/to_dense round-trip + sparsity stats.
add_executable(test_compop_blocksparse test_compop_blocksparse.cpp)
target_link_libraries(test_compop_blocksparse PRIVATE compop)
add_test(
  NAME compop_blocksparse
  COMMAND
    test_compop_blocksparse ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)

# gpu_resident_batched_gemm: distinct blocks uploaded once, pointer-referenced, no packing
# (VRAM-minimal). Skips when no CUDA device is present.
add_executable(test_gpu_resident test_gpu_resident.cpp)
target_link_libraries(test_gpu_resident PRIVATE compop)
add_test(NAME gpu_resident COMMAND test_gpu_resident)

# Residency by operand id: copies and stubs of a registered operator resolve to its slot, decoys at
# its address do not, a row slice resolves into it, the cre slot serves des in a region at the chain's
# tail, a block without an id cannot be registered. Skips without a CUDA device.
add_executable(test_operand_residency test_operand_residency.cpp)
target_link_libraries(test_operand_residency PRIVATE compop)
add_test(NAME operand_residency COMMAND test_operand_residency)

# The fatal-signal report: one report per process, then death by the signal.
add_executable(test_crash_report test_crash_report.cpp)
target_link_libraries(test_crash_report PRIVATE compop)
add_test(NAME crash_report COMMAND test_crash_report)

# Memory ledger: tag bookkeeping, and on a GPU the backend's bookings against the device.
add_executable(test_mem_ledger test_mem_ledger.cpp)
target_link_libraries(test_mem_ledger PRIVATE compop)
add_test(NAME mem_ledger COMMAND test_mem_ledger)
# Compares the device's free memory before and after its allocations: no other test alongside.
set_tests_properties(
  mem_ledger
  PROPERTIES
    RUN_SERIAL
      TRUE
)

# The memory model: forecast sets per space and phase, and the bond phase of a host phase path.
add_executable(test_mem_model test_mem_model.cpp)
target_link_libraries(test_mem_model PRIVATE compop)
add_test(NAME mem_model COMMAND test_mem_model)

# Memory capacities from a stand-in /proc and cgroup v1/v2 tree, a free-space stub and the knobs.
add_executable(test_mem_capacity test_mem_capacity.cpp)
target_link_libraries(test_mem_capacity PRIVATE compop)
add_test(NAME mem_capacity COMMAND test_mem_capacity)

# Memory estimates from block shapes against the engine's layouts, on a short run's blocks.
add_executable(test_mem_estimate test_mem_estimate.cpp)
target_link_libraries(test_mem_estimate PRIVATE compop)
add_test(
  NAME mem_estimate
  COMMAND
    test_mem_estimate ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
set_tests_properties(
  mem_estimate
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=2"
)

# The memory planner's policy V0 against the engine's decisions, table-driven, and the live-set table.
add_executable(test_mem_planner test_mem_planner.cpp)
target_link_libraries(test_mem_planner PRIVATE compop)
add_test(NAME mem_planner COMMAND test_mem_planner)

# A test's PYTHONPATH extends the one CMake was configured under instead of replacing it:
# module-based installations (Lmod/EasyBuild) provide numpy, scipy and mpi4py only through
# PYTHONPATH.
set(TEST_PYTHONPATH_TAIL "")
if(NOT "$ENV{PYTHONPATH}" STREQUAL "")
  set(TEST_PYTHONPATH_TAIL ":$ENV{PYTHONPATH}")
endif()

# gpu_dmrg_scf: the PySCF fcisolver interface (python/gpu_dmrg/pyscf/) driving the compop GPU
# engine through stock mcscf.CASCI/CASSCF/UCASCI/UCASSCF. Two gates, split by what they need.
#
# pyscf_contract — the duck-typed fcisolver contract, mechanically. PySCF has no ABC for a
# solver: every requirement is a getattr probe, a keyword-binding assumption, or an attribute
# PySCF writes onto the object, and none of them fail loudly when broken — the run just takes
# a different code path. Proves required members present; getattr-probed ones absent (a stub
# there routes CASSCF into the dense CI algebra an MPS cannot do); every upstream call shape
# still binds; check_sanity silent after PySCF writes orbsym/mol; the guards (nroots > 1, RDMs
# with no retained MPS) raise before the engine is reached; both integral conventions
# normalized the right way round — CASCI hands a 4-fold-packed ERI, UCASCI hands already-dense
# blocks, and restoring the latter changes the Hamiltonian silently. Plus the assumptions about
# pyscf itself that the design rests on, so an upstream change fails here with a reason.
# Needs neither a CUDA device nor a built _compop (the extension is imported lazily, after
# every guard checked here), hence no target dependency and no PYTHONPATH: it is fast, and it
# cannot be masked by a build failure.
add_test(
  NAME pyscf_contract
  COMMAND
    ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_contract.py
)
set_tests_properties(
  pyscf_contract
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=4"
)

# ci_to_mps — gpu_dmrg.state.ci.dets_to_mps, the CI wavefunction -> right-canonical MPS decomposition
# (Li 2021, Electron. Struct. 3 014001 §2.2) that feeds the trial-start path its isometries.
# Registered separately for the same reason as pyscf_contract: pure numpy, no CUDA device and no
# built extension, so a build failure cannot mask it.
# What it proves, all of it silent-failure territory: the MPS is right-canonical and provably
# not left-canonical (a left-canonical one has the right shapes everywhere and would start the
# env warm-up against a non-orthonormal basis — wrong energy, no crash); the env row index really
# is c*blockDim + r, checked element by element rather than by shape, since swapping the two
# indices leaves an isometry of the same size; bonds are sector-contiguous and in kSiteQN order,
# which is what makes the last bond chain onto init_renorm_block's 4-state basis; and a CI vector
# that does not reach all 4 gets the missing states back as zero rows, each at its own index in
# that basis, rather than being renormalized against a smaller block. Also gates that truncation keeps the isometry and that output is deterministic.
# And an energy: a real CISD wavefunction is encoded, decoded through mps_to_fcivec and contracted
# with pyscf's own Hamiltonian, untruncated (an equality, 1.8e-15) and truncated (degrading in
# step with the discarded weight). That is not redundant with the checks above — it is the only
# one that sees the Eq. 13 sign convention. Dropping that phase leaves the discarded weight, the
# amplitude reconstruction and the right-canonicality bit-for-bit identical while moving the
# energy by 1.18e-02 Ha, which test_the_energy_gate_detects_a_sign_error asserts as a negative
# control so that weakening the energy check fails the suite. The pyscf cases skip without pyscf.
# No PYTHONPATH is passed, deliberately: tests/python/conftest.py puts <root>/python on sys.path,
# which is what makes `import gpu_dmrg` resolve here and under a bare `pytest tests/python`. An
# editable install of python/ is not required; where one exists it points at the same files.
add_test(
  NAME ci_to_mps
  COMMAND
    ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_ci_to_mps.py
)
# MKL too, not just OMP: this gate runs pyscf SCF/CISD and an integral transform, and
# lib.num_threads(1) reaches pyscf's OpenMP but not MKL's reductions inside numpy.
set_tests_properties(
  ci_to_mps
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)

# mps_io — the block-sparse MPS file. Beside ci_to_mps for the same reason: pure numpy, so it
# must not need the extension to run. Its three silent failures (the block set, the C/T
# transpose, the bond index order) are all checked, and an energy carries the sign convention.
add_test(
  NAME mps_io
  COMMAND
    ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mps_io.py
)
set_tests_properties(
  mps_io
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1"
)

# mps_state — the Mps object over the two. Gates the contract, not the numerics: that an exported
# export reports itself partial and refuses to be measured, that a complete one reads its own
# (n_elec, 2Sz) off bond 0, and that to_fcivec's size guard fires before the work.
# NAME mps_state, not mps: `mps` is already test_mps.cpp's gate.
add_test(
  NAME mps_state
  COMMAND
    ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mps_state.py
)
set_tests_properties(
  mps_state
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1"
)

# mps_quimb — the symmray/quimb conversion. CI installs both libraries, so this runs there; the
# skip regex covers a tree without them, where a run that converts nothing must report Skipped
# rather than green.
# An all-skipped run collects nothing and exits 5, so the regex is what makes it Skipped rather
# than Failed. Two things have to be off for it to match: -q, which drops the "=" fill, and
# colour, which puts an escape between "= " and the count. CI has colour on, a terminal does not.
# -W error::UserWarning: symmray warns when an odd-parity array is built without a dummy mode,
# which is a dropped sign rather than a note. The energy cases undo it with a mark, which takes
# precedence over the command line — a module-level pytestmark would not, it wins over marks.
add_test(
  NAME mps_quimb
  COMMAND
    ${Python_EXECUTABLE} -m pytest -p no:cacheprovider --color=no -W
    error::UserWarning ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mps_quimb.py
)
set_tests_properties(
  mps_quimb
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1"
    SKIP_REGULAR_EXPRESSION
      "no tests ran|= [0-9]+ skipped"
)

# mps_dets — the MPS read back out as determinants. The pruning claims to lose nothing above
# the cutoff, which holds only because it is right-canonical, so the set is checked against
# brute force: every determinant of the sector, one amplitude each, no pruning. The bound is then
# broken on purpose and required to lose determinants, or that comparison proves nothing. The
# interleave sign is invisible to all of it and carries its own energy gate and negative control.
add_test(
  NAME mps_dets
  COMMAND
    ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mps_dets.py
)
set_tests_properties(
  mps_dets
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1"
)

# mps_dets_block2 — the same read-out against block2's get_csf_coefficients, which is an
# independent implementation with identical conventions (SZ mode returns the same 0/1/2/3 digits,
# and fci_conv is our interleave_sign). Our side builds its MPS from pyscf's FCI vector rather
# than from a solve, so what is compared is the read-out alone. SKIP_REGULAR_EXPRESSION because a
# missing external oracle must report Skipped and not green — that is the whole risk
# of a gate whose dependency is not installed by default. No -q and no colour, as for mps_quimb:
# either one keeps the regex from matching.
add_test(
  NAME mps_dets_block2
  COMMAND
    ${Python_EXECUTABLE} -m pytest -p no:cacheprovider --color=no
    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mps_dets_block2.py
)
set_tests_properties(
  mps_dets_block2
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
    SKIP_REGULAR_EXPRESSION
      "= [0-9]+ skipped"
)

# pyscf_dmrgci_* — everything, including the cases that actually solve: the RDM conventions
# against pyscf's own make_rdm1s, and the N2 CAS(4,4) energy against dmrgscf's published
# reference (an independent number, not a self-comparison). Engine-driving cases self-skip
# without a CUDA device (GPU-only engine), so this stays green on a CPU-only box. The four
# make_rdm1s atom cases gate that the RDMs belong to the retained state: a cold start that
# converges onto an excited state reports the right energy with the wrong RDMs.
# repro_compop_rdm_atoms.py is the wider standalone diagnostic.
# test_ci_trial.py is the join between ci_to_mps and compop_trial — those two gate the conversion
# and the engine separately, and neither answers whether what pyscf produced gives the right
# energy on the first sweep. It needs pyscf and a device, so it is generated here, not beside
# ci_to_mps.
#
# One gate per file, not one for the directory: as a single invocation the whole directory would
# dominate the suite and print nothing until it finished, which reads as a hang.
# CONFIGURE_DEPENDS keeps what the glob is for: a new test file re-runs configure by itself. The
# pyscf_dmrgci_ prefix keeps `ctest -R pyscf_dmrgci` selecting the whole family.
#
# Threads are pinned per file. Three files need single threads because get_h1eff is not
# byte-reproducible under threaded BLAS and their cells sit near basin boundaries, but only
# test_noise_escape.py pins it itself (lib.num_threads(1), module scope). With one pytest process
# per file that pin does not reach the other two, which would then land in either basin from run
# to run. MKL_NUM_THREADS too: lib.num_threads reaches pyscf's OpenMP, not MKL's reductions
# inside numpy.
file(
  GLOB COMPOP_PYTEST_FILES
  CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/python/test_*.py
)
# test_contract.py is pyscf_contract's alone: that gate deliberately gets no PYTHONPATH and no
# target dependency so it cannot be masked by a build failure, and a uniform gate here would hand
# it the extension and weaken the claim.
# test_ci_to_mps.py is the ci_to_mps gate's, for exactly the same reason; test_mps_io.py,
# test_mps_state.py and test_mps_dets.py likewise, and test_mps_dets_block2.py, which needs no
# extension either. test_mps_dets_physics.py stays in the glob: it drives the engine, so it
# belongs with the family that needs a device.
list(
  REMOVE_ITEM COMPOP_PYTEST_FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/python/test_contract.py
  ${CMAKE_CURRENT_SOURCE_DIR}/python/test_ci_to_mps.py
  ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mps_io.py
  ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mps_quimb.py
  ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mps_state.py
  ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mps_dets.py
  ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mps_dets_block2.py
)
# The one file that must stay threaded: TestIntegralReproducibility is a live sentinel for the
# non-reproducible threaded get_h1eff ("if this ever starts passing, the constraint has gone
# away"). Pinned to 1 it would skip permanently and stop watching.
set(
  COMPOP_PYTEST_THREADS4
  ${CMAKE_CURRENT_SOURCE_DIR}/python/test_engine_gates.py
)
foreach(f IN LISTS COMPOP_PYTEST_FILES)
  get_filename_component(stem ${f} NAME_WE)
  string(
    REGEX REPLACE "^test_"
    ""
    stem
    "${stem}"
  )
  if(f IN_LIST COMPOP_PYTEST_THREADS4)
    set(compop_pytest_threads "OMP_NUM_THREADS=4")
  else()
    set(compop_pytest_threads "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
  endif()
  # --durations=5 puts the per-test cost into every log; no -q because the log is only ever read
  # on failure, where the names and counts are what help.
  add_test(
    NAME pyscf_dmrgci_${stem}
    COMMAND
      ${Python_EXECUTABLE} -m pytest -p no:cacheprovider --durations=5 ${f}
  )
  # A file whose every case skipped reports Skipped, not green. pytest orders its summary failed,
  # passed, skipped, so "= N skipped" is the first category only when nothing passed or failed; a
  # mixed run reads "= 6 passed, 2 skipped in ..." and does not match. Set here rather than in the
  # block at the end of the file because the gate names are generated.
  set_tests_properties(
    pyscf_dmrgci_${stem}
    PROPERTIES
      ENVIRONMENT
        "PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL};${compop_pytest_threads}"
      SKIP_REGULAR_EXPRESSION
        "= [0-9]+ skipped"
  )
endforeach()

# --- MPI gates: the same sweep/OOC binaries distributed over 2 ranks. The µ-terms are
# rank-sliced with a σ-Allreduce per Davidson iteration, so the energies must still hit their
# references on every rank (the launcher propagates any rank's failure). CPU-deterministic
# settings; the GPU variant falls back to the CPU executor on machines without a device. The
# root-as-user overrides are inert outside root containers.
#
# Every multi-rank gate goes through python/mpi_gate.py, for three things:
#   - a box whose launcher does not work skips instead of going red. Inside a Slurm allocation,
#     from inside a container, OpenMPI dies in ras_base_allocate.c before any test code runs,
#     which says nothing about the engine;
#   - it bounds the run, so a deadlock fails in minutes rather than sitting on ctest's 1500 s
#     default;
#   - it lets a gate ask for more than one node (--nodes) and say why it cannot have one.
# The launcher still comes from CMake's own MPI discovery. Python scripts run under mpi4py's runner
# (`-m mpi4py`): an exception on one rank aborts every rank instead of leaving the others waiting.
set(
  COMPOP_MPI_ENV
  "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1"
)
# `--flag=value`, not `--flag value`: MPIEXEC_NUMPROC_FLAG is `-n`, and argparse reads a
# bare `-n` as another option rather than as this one's value.
set(
  COMPOP_MPI_GATE
  ${Python_EXECUTABLE}
  -u
  ${CMAKE_CURRENT_SOURCE_DIR}/python/mpi_gate.py
  --launcher=${MPIEXEC_EXECUTABLE}
  --numproc-flag=${MPIEXEC_NUMPROC_FLAG}
)
add_test(
  NAME compop_sweep_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 -- $<TARGET_FILE:test_compop_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
)
set_tests_properties(
  compop_sweep_mpi2
  PROPERTIES
    ENVIRONMENT
      "${COMPOP_MPI_ENV}"
)
# The spin-adapted sweep above one rank: distributed terms over replicated blocks, rank 0's state
# authoritative — the same gate as at one rank (its energies are exact references), both sides
# of the device/host comparison included when a device is present.
add_test(
  NAME compop_su2_sweep_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 600 --
    $<TARGET_FILE:test_compop_su2_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)
set_tests_properties(
  compop_su2_sweep_mpi2
  PROPERTIES
    ENVIRONMENT
      "${COMPOP_MPI_ENV}"
)
# The SU(2) formings above one rank: owned sources only (the foreign ones poisoned), the outputs
# completed across the ranks.
add_test(
  NAME compop_su2_form_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 --
    $<TARGET_FILE:test_compop_su2_form>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)
set_tests_properties(
  compop_su2_form_mpi2
  PROPERTIES
    ENVIRONMENT
      "${COMPOP_MPI_ENV}"
)
# The SU(2) grow above one rank: the owned A^k/B^k and S' and the completed S'/H against the oracle.
foreach(np 2 3)
  add_test(
    NAME compop_su2_grow_dist_mpi${np}
    COMMAND
      ${COMPOP_MPI_GATE} --np ${np} --timeout 300 --
      $<TARGET_FILE:test_compop_su2_grow_dist>
      ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
  )
  set_tests_properties(
    compop_su2_grow_dist_mpi${np}
    PROPERTIES
      ENVIRONMENT
        "${COMPOP_MPI_ENV}"
  )
endforeach()
add_test(
  NAME compop_sweep_gpu_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 -- $<TARGET_FILE:test_compop_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
)
set_tests_properties(
  compop_sweep_gpu_mpi2
  PROPERTIES
    ENVIRONMENT
      "COMPOP_GPU=1;${COMPOP_MPI_ENV}"
)
# Same, but forcing the comp-S device-region reduce (build_comp_S_facs_*_gpu_reduced +
# gpu_allreduce_region) on top of a non-CUDA-aware MPI (host-staged) — exercises the device-region
# forming/layout/reduce path in CI. In production the path is gated on compop_mpi_gpu_aware().
add_test(
  NAME compop_sweep_gpu_devred_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 -- $<TARGET_FILE:test_compop_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
)
set_tests_properties(
  compop_sweep_gpu_devred_mpi2
  PROPERTIES
    ENVIRONMENT
      "COMPOP_GPU=1;COMPOP_S_DEVICE_REDUCE=1;${COMPOP_MPI_ENV}"
)
# Same, with a forming budget so small that the on-demand P/Q output regions and the comp-S region
# must be slabbed, and — the point of this budget — the P/Q partition mixes whole sector pairs with
# output ranges of a pair too large to fit. A mismatch between a slab's output range and what its
# entries expect corrupts the complementary operators, which shows up as an energy below FCI (the
# lossless assertion above catches it).
# The other budgets in the suite exercise only all-whole or all-range partitions.
add_test(
  NAME compop_sweep_gpu_slabmix_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 -- $<TARGET_FILE:test_compop_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
)
set_tests_properties(
  compop_sweep_gpu_slabmix_mpi2
  PROPERTIES
    ENVIRONMENT
      "COMPOP_GPU=1;COMPOP_S_DEVICE_REDUCE=1;COMPOP_WASTACK_CHUNK_DOUBLES=32;${COMPOP_MPI_ENV}"
)
# The Davidson VRAM handback + the slab pipelines together: the matvec ctor copies its cre/des
# region operands into d_op and frees the region every bond (CD_RELEASE=1 forces what the auto
# policy reserves for large regions), the grow re-hydrates its side, and the tiny slab budgets
# drive both pipelined completions (comp-S and P/Q) through multi-slab ping-pong.
add_test(
  NAME compop_sweep_gpu_handback_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 -- $<TARGET_FILE:test_compop_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
)
set_tests_properties(
  compop_sweep_gpu_handback_mpi2
  PROPERTIES
    ENVIRONMENT
      "COMPOP_GPU=1;COMPOP_S_DEVICE_REDUCE=1;COMPOP_CD_RELEASE=1;COMPOP_WASTACK_CHUNK_DOUBLES=32;COMPOP_COMPS_SLAB_DOUBLES=2048;${COMPOP_MPI_ENV}"
)
# The distributed Davidson subspace: at np=2 every rank owns half of each Krylov vector, so the
# matvec input comes from an all-gather and σ from a reduce-scatter. The energy must match the
# single-rank reference — the slicing changes which rank sums which rows, and the completions are
# exact sums, so the sweep still lands on the same state.
add_test(
  NAME compop_sweep_gpu_davdist_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 -- $<TARGET_FILE:test_compop_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
)
set_tests_properties(
  compop_sweep_gpu_davdist_mpi2
  PROPERTIES
    ENVIRONMENT
      "COMPOP_GPU=1;COMPOP_S_DEVICE_REDUCE=1;COMPOP_DAV_RESERVE_DIM=4;${COMPOP_MPI_ENV}"
)
# OOC under MPI: every rank pages its own replica into its own (host_pid_token) scratch dir; the
# in-memory and OOC energies must stay bit-identical per rank.
add_test(
  NAME compop_ooc_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 -- $<TARGET_FILE:test_compop_ooc>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
set_tests_properties(
  compop_ooc_mpi2
  PROPERTIES
    ENVIRONMENT
      "${COMPOP_MPI_ENV}"
)
# trial_mps validation at 2 ranks. The single-rank gate cannot reach the cross-rank checksum, and
# that is where a non-finite input is worst: NaN == NaN is false, so `sum == root` fails on every
# rank at once and it is reported as a rank disagreement, which it is not. Gates both
# directions — a non-finite set named as non-finite, a genuinely per-rank one still caught.
add_test(
  NAME compop_trial_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 -- $<TARGET_FILE:test_compop_trial>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump 24 3
)
set_tests_properties(
  compop_trial_mpi2
  PROPERTIES
    ENVIRONMENT
      "${COMPOP_MPI_ENV}"
)

# mps_dets_mpi2/3 — `dets_from_mps(comm=...)`: rank 0 holds the serial call's answer, the shares
# add up to it, and a failure on one rank is raised on all. Three ranks as well as two, so the deal
# is not only ever halves. The shares themselves are gated serially in test_mps_dets.py.
foreach(np 2 3)
  add_test(
    NAME mps_dets_mpi${np}
    COMMAND
      ${COMPOP_MPI_GATE} --np ${np} --timeout 300 -- ${Python_EXECUTABLE} -u -m
      mpi4py ${CMAKE_CURRENT_SOURCE_DIR}/python/mps_dets_mpi.py
  )
  set_tests_properties(
    mps_dets_mpi${np}
    PROPERTIES
      ENVIRONMENT
        "${COMPOP_MPI_ENV}"
      SKIP_REGULAR_EXPRESSION
        "SKIP:"
  )
endforeach()
# comm_self_mpi2 — rank 0 alone runs a session on COMM_SELF between two uses of a session on all
# ranks; the world session must not notice (the communicator, its topology, owner table and device
# communicators belong to the run, not to the process).
add_test(
  NAME comm_self_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 -- ${Python_EXECUTABLE} -u -m mpi4py
    ${CMAKE_CURRENT_SOURCE_DIR}/python/comm_self_mpi.py
)
set_tests_properties(
  comm_self_mpi2
  PROPERTIES
    ENVIRONMENT
      "${COMPOP_MPI_ENV};PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL}"
    SKIP_REGULAR_EXPRESSION
      "SKIP:"
)
# The host engine above one rank with truncated, out-of-core blocks (U(1) and SU(2)): the stores
# distributed and the foreign cre/des read through windows, the energy and 1-RDM the one-rank ones.
add_test(
  NAME compop_host_dist_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 900 -- ${Python_EXECUTABLE} -u -m mpi4py
    ${CMAKE_CURRENT_SOURCE_DIR}/python/host_dist_mpi.py
)
add_test(
  NAME compop_host_dist_np3
  COMMAND
    ${COMPOP_MPI_GATE} --np 3 --timeout 900 -- ${Python_EXECUTABLE} -u -m mpi4py
    ${CMAKE_CURRENT_SOURCE_DIR}/python/host_dist_mpi.py
)
set_tests_properties(
  compop_host_dist_mpi2
  compop_host_dist_np3
  PROPERTIES
    ENVIRONMENT
      "${COMPOP_MPI_ENV};PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL}"
    SKIP_REGULAR_EXPRESSION
      "SKIP:"
)
# A rank that owns no P/Q outputs, on one card. At np=6 rank 0 owns none of H4's right-edge P/Q
# outputs and must still take part in the forming the other ranks run; skipping it ends in
# MPI_ERR_TRUNCATE or a hang.
add_test(
  NAME compop_sweep_gpu_np6
  COMMAND
    ${COMPOP_MPI_GATE} --np 6 --timeout 300 -- $<TARGET_FILE:test_compop_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
)
set_tests_properties(
  compop_sweep_gpu_np6
  PROPERTIES
    ENVIRONMENT
      "COMPOP_GPU=1;${COMPOP_MPI_ENV}"
)
# The S split forced at small rank counts (COMPOP_S_SPLIT=2, every comp-S key in at least 4 parts):
# the parts' rows downloaded from the device region (GPU) or cut from the host merge (CPU), the
# coupling terms of a key applied by several ranks. Lossless H4: the energy is the reference.
add_test(
  NAME compop_sweep_ssplit_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 -- $<TARGET_FILE:test_compop_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
)
set_tests_properties(
  compop_sweep_ssplit_mpi2
  PROPERTIES
    ENVIRONMENT
      "COMPOP_S_SPLIT=2;COMPOP_S_SPLIT_PARTS=4;${COMPOP_MPI_ENV}"
)
add_test(
  NAME compop_sweep_gpu_ssplit_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 -- $<TARGET_FILE:test_compop_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
)
set_tests_properties(
  compop_sweep_gpu_ssplit_mpi2
  PROPERTIES
    ENVIRONMENT
      "COMPOP_GPU=1;COMPOP_S_DEVICE_REDUCE=1;COMPOP_S_SPLIT=2;COMPOP_S_SPLIT_PARTS=4;${COMPOP_MPI_ENV}"
)
add_test(
  NAME compop_sweep_gpu_ssplit_np4
  COMMAND
    ${COMPOP_MPI_GATE} --np 4 --timeout 300 -- $<TARGET_FILE:test_compop_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
)
set_tests_properties(
  compop_sweep_gpu_ssplit_np4
  PROPERTIES
    ENVIRONMENT
      "COMPOP_GPU=1;COMPOP_S_DEVICE_REDUCE=1;COMPOP_S_SPLIT=2;COMPOP_S_SPLIT_PARTS=4;${COMPOP_MPI_ENV}"
)
# The SU(2) S split forced at small rank counts: the S' rows of the parts downloaded from the device
# region (GPU) or cut from the host reduction (CPU), the coupling terms of a key applied by several
# ranks. The same exact energies as without the split.
add_test(
  NAME compop_su2_sweep_ssplit_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 600 --
    $<TARGET_FILE:test_compop_su2_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)
set_tests_properties(
  compop_su2_sweep_ssplit_mpi2
  PROPERTIES
    ENVIRONMENT
      "COMPOP_S_SPLIT=2;COMPOP_S_SPLIT_PARTS=4;${COMPOP_MPI_ENV}"
)
add_test(
  NAME compop_su2_sweep_ssplit_np3
  COMMAND
    ${COMPOP_MPI_GATE} --np 3 --timeout 600 --
    $<TARGET_FILE:test_compop_su2_sweep>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
    ${CMAKE_CURRENT_SOURCE_DIR}/data/li_def2svp_cas53.fcidump
)
set_tests_properties(
  compop_su2_sweep_ssplit_np3
  PROPERTIES
    ENVIRONMENT
      "COMPOP_S_SPLIT=2;COMPOP_S_SPLIT_PARTS=4;${COMPOP_MPI_ENV}"
)
# The 2D grid over 2 ranks (one row of two columns) and over 4 (two rows of two columns, the row
# and column communicators split from the run's): see compop_dist2d.
add_test(
  NAME compop_dist2d_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 900 -- $<TARGET_FILE:test_compop_dist2d>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
    ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
set_tests_properties(
  compop_dist2d_mpi2
  PROPERTIES
    ENVIRONMENT
      "${COMPOP_MPI_ENV}"
)
add_test(
  NAME compop_dist2d_np4
  COMMAND
    ${COMPOP_MPI_GATE} --np 4 --timeout 900 -- $<TARGET_FILE:test_compop_dist2d>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump -2.166387448635
    ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
set_tests_properties(
  compop_dist2d_np4
  PROPERTIES
    ENVIRONMENT
      "${COMPOP_MPI_ENV}"
)
# The three 2D runs take minutes per rank count on a small device; the CI test jobs leave out the
# label long, the full suite on the cluster runs them.
set_tests_properties(
  compop_dist2d_mpi2
  compop_dist2d_np4
  PROPERTIES
    LABELS
      long
)
# A grow without a parent context: with the A/B stash off no grow has one, and the energy must
# not move.
add_test(
  NAME parentless_grow_2rank
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 600 -- ${Python_EXECUTABLE} -u -m mpi4py
    ${CMAKE_CURRENT_SOURCE_DIR}/python/parentless_grow_2rank.py
)
set_tests_properties(
  parentless_grow_2rank
  PROPERTIES
    ENVIRONMENT
      "PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL};OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;MKL_THREADING_LAYER=GNU;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1"
)

# pyscf_dmrgci_mpi2 — the PySCF interface at 2 ranks. Everything above it is C++; nothing in
# the suite drove gpu_dmrg_scf.py above one rank, which is where its distinctive failure lives:
# under the documented launch (srun -n <ranks> ... python driver.py) every rank runs the whole
# script and calls mc.get_h1eff() for itself, and that call is not byte-reproducible under
# threaded BLAS. Ranks would then build µ-terms from different
# Hamiltonians while rank 0's Ψ/energy broadcast papers over the difference — a plausible wrong
# number, not a crash.
#
# What it proves, and why each needs the process layout: (a) the integrals are broadcast, tested
# adversarially — the non-root ranks are handed integrals corrupted by ~1e-3 Ha and must still
# return rank 0's energy, which fails without _sync_integrals; (b) one GPU per rank and the GPU
# actually taken, since use_gpu is an allreduce-min and one device-less rank demotes the whole
# job to the CPU executor silently; (c) energy and RDMs bit-identical on every rank; (d) OOC +
# scratch_dir at 2 ranks; (e) CASSCF completing without deadlock, the micro-iteration path being
# the one most likely to have a rank take a different branch. Not pytest and not named test_*:
# pyscf_dmrgci globs this directory and must not collect a file that needs a launcher.
# Self-skips (exit 0) unless every rank sees its own CUDA device — the engine is GPU-only, so
# the CPU executor is not a stand-in — which keeps it green on 1-GPU and CPU-only machines.
# OMP_NUM_THREADS is deliberately 4, matching pyscf_dmrgci: the threaded-BLAS drift is the
# condition being defended against, so pinning it to 1 would test the easy case.
add_test(
  NAME pyscf_dmrgci_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 600 -- ${Python_EXECUTABLE} -u -m mpi4py
    ${CMAKE_CURRENT_SOURCE_DIR}/python/mpi2_driver.py
)
set_tests_properties(
  pyscf_dmrgci_mpi2
  PROPERTIES
    ENVIRONMENT
      "GPU_DMRG_TEST_CELL=4,4,200;PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL};OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1"
)

# State-averaged runs of several roots over 2 ranks (U(1) device and host, SU(2) device; U(1) and SU(2)
# on the host unless every rank has a card of its own): every root is PySCF FCI's to 1e-9, and the
# two-rank energies and roots are the one-rank ones (1e-10).
add_test(
  NAME compop_excited_states_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 1800 -- ${Python_EXECUTABLE} -u -m
    mpi4py ${CMAKE_CURRENT_SOURCE_DIR}/python/excited_states_mpi.py
)
set_tests_properties(
  compop_excited_states_mpi2
  PROPERTIES
    ENVIRONMENT
      "PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL};OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1"
)

# The same 2 ranks on the large cell. M=512 is the cheapest point that still reproduces pyscf's
# CASCI: M=128 misses it by 1.4e-04, and 256, 512 and 1024 agree with each other to 4e-14 while
# 512 is the smallest that converges every solve in 2 sweeps.
add_test(
  NAME pyscf_dmrgci_mpi2_large
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 600 -- ${Python_EXECUTABLE} -u -m mpi4py
    ${CMAKE_CURRENT_SOURCE_DIR}/python/mpi2_driver.py
)
set_tests_properties(
  pyscf_dmrgci_mpi2_large
  PROPERTIES
    ENVIRONMENT
      "GPU_DMRG_TEST_CELL=10,10,512;PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL};OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1"
)

# No separate CASSCF gate for ranks that diverge on the micro-iteration count: reproducing the
# divergence takes ~14 macroiterations and is a race. The design is the guarantee instead, with
# rank 0 deciding anything nondeterministic and broadcasting it, and mpi2_driver.py section [6]
# checks that the wrapper enforcing it is installed. GPU_DMRG_TEST_MACRO caps the macroiterations
# for a manual reproducer.

# twogpu_2rank — one GPU per rank, on a run large enough for that claim to have content.
# pyscf_dmrgci_mpi2 above gates correctness on a CAS(4,4) chosen to be fast, where the device
# pool peaks around 0.1 MiB; it can honestly say "the GPU executor was reached" and no more.
# This runs CAS(10,10) at M=400, where each rank allocates hundreds of MiB, and asserts the
# property that adding a card is supposed to buy: the working set distributes. The single-GPU
# reference is measured in-run over a rank-0 self-communicator rather than pinned, so it tracks
# the engine instead of going stale.
# Asserts no timing: at this size the per-Davidson-iteration collectives dominate, so more ranks
# can be slower than one and gating a speedup would encode a property of the machine. Skips itself
# unless it sees >= 2 CUDA devices, so it stays green on 1-GPU and CPU-only machines.
add_test(
  NAME twogpu_2rank
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 600 -- ${Python_EXECUTABLE} -u -m mpi4py
    ${CMAKE_CURRENT_SOURCE_DIR}/python/twogpu_2rank.py
)
set_tests_properties(
  twogpu_2rank
  PROPERTIES
    ENVIRONMENT
      "PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL};OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1"
)

# nccl_masked_2rank — the other way to bind one card per rank must reach the same transport.
# twogpu_2rank above binds by ordinal, the whole node visible; this one masks with
# CUDA_VISIBLE_DEVICES=$LOCAL_RANK, which is what most launchers and container runtimes do and
# which leaves every rank's card at ordinal 0. Ordinals cannot tell that correct 1:1 binding
# from two ranks on one card; a check on them would take it for a shared card and drop NCCL
# silently, with a correct answer and a far slower device transport. Identity is the PCI bus
# id, on both the C++ NCCL check and the Python one-GPU-per-rank preflight
# (gpu_dmrg/launch.py), and this is the only launch that distinguishes the two keys: with the
# ordinal key the gate fails on the check named below and exits 1. Asserts "not read as a
# shared card" rather than "NCCL is up" — NCCL can fail to init for host reasons (no CUDA IPC, a
# 64 MB /dev/shm) that are not an engine fault, and nccl_skip_reason() separates those, so an
# unwilling host skips instead of going red. Skips itself unless the two ranks mask to two
# distinct cards.
add_test(
  NAME nccl_masked_2rank
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 600 -- ${Python_EXECUTABLE} -u -m mpi4py
    ${CMAKE_CURRENT_SOURCE_DIR}/python/nccl_masked_2rank.py
)
set_tests_properties(
  nccl_masked_2rank
  PROPERTIES
    ENVIRONMENT
      "PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL};OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU;OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1"
)

# --- Across a node boundary. Every MPI gate above runs on one node. The rank-ownership faults
# follow the rank count, not the layout, so compop_sweep_gpu_np6 and parentless_grow_2rank cover
# them on one card. These gate the cross-node layout itself.
#
# These will usually skip, which is honest: a cross-node layout has to be created from outside
# the container (`srun` wraps `singularity exec`, and an image ships no batch-system client), so a
# gate inside the image cannot make one and says so. To arm them, run ctest from a batch script
# (not under srun, which nests and deadlocks) in a job with >= 2 nodes and >= 4 tasks each.
# mpi_gate.py places the ranks with srun or with mpirun and a hostfile, whichever the site
# provides; tests/multinode/ is the same thing outside ctest.
#
# Both cells at 8 ranks, named by the gate. CAS(4,4) is expected to skip there: at np=8 it comes
# out 5.7e-4 Ha below exact. Registered anyway rather than omitted, so the limit is reported
# by the run instead of asserted here.
add_test(
  NAME pyscf_dmrgci_multinode
  COMMAND
    ${COMPOP_MPI_GATE} --np 8 --nodes 2 --timeout 900 -- ${Python_EXECUTABLE} -u
    -m mpi4py ${CMAKE_CURRENT_SOURCE_DIR}/python/mpi2_driver.py
)
set_tests_properties(
  pyscf_dmrgci_multinode
  PROPERTIES
    ENVIRONMENT
      "GPU_DMRG_TEST_CELL=10,10,512;PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL};OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU"
)

add_test(
  NAME pyscf_dmrgci_multinode_small
  COMMAND
    ${COMPOP_MPI_GATE} --np 8 --nodes 2 --timeout 900 -- ${Python_EXECUTABLE} -u
    -m mpi4py ${CMAKE_CURRENT_SOURCE_DIR}/python/mpi2_driver.py
)
set_tests_properties(
  pyscf_dmrgci_multinode_small
  PROPERTIES
    ENVIRONMENT
      "GPU_DMRG_TEST_CELL=4,4,200;PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL};OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU"
)

# The distribution claim, across the boundary. No new assertion: twogpu_2rank's bound is already
# np-generic — worst < (0.5 + 0.5/np) * solo — and its device check is already node-scoped.
add_test(
  NAME twogpu_multinode
  COMMAND
    ${COMPOP_MPI_GATE} --np 8 --nodes 2 --timeout 900 -- ${Python_EXECUTABLE} -u
    -m mpi4py ${CMAKE_CURRENT_SOURCE_DIR}/python/twogpu_2rank.py
)
set_tests_properties(
  twogpu_multinode
  PROPERTIES
    ENVIRONMENT
      "PYTHONPATH=$<TARGET_FILE_DIR:_compop>${TEST_PYTHONPATH_TAIL};OMP_NUM_THREADS=4;MKL_THREADING_LAYER=GNU"
)

# (the SKIP_REGULAR_EXPRESSION for every self-skipping gate is at the end of this file, where all
# of them exist)

# Out-of-core round trip on N2: in-memory and out-of-core energies stay bit-identical (CPU,
# deterministic).
add_test(
  NAME compop_ooc_n2
  COMMAND
    test_compop_ooc ${CMAKE_CURRENT_SOURCE_DIR}/data/n2_sto3g.fcidump
)
set_tests_properties(
  compop_ooc_n2
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)

# Pin BLAS to one thread for the compop tests that run the complementary-operator matvec / a sweep. The matvec
# accumulates with beta=1 into shared C, which is only correct with single-thread BLAS
# (matrix.hpp); under the devcontainer's OMP_NUM_THREADS=4, MKL would parallelise the batched
# GEMM's items and intermittently corrupt the result. compop has no OpenMP of its own, so this just
# removes unwanted MKL threading (it does not touch the container's OMP setting). compop_sweep_gpu is
# pinned above (with COMPOP_GPU); compop_bsmatvec/compop_gpu pin in their own main().
set_tests_properties(
  compop_matvec_h2
  compop_matvec_h4
  compop_factorized_h2
  compop_factorized_h4
  compop_truncate
  compop_sweep
  compop_bsmatvec_h4
  compop_dotblocks
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)

# Report every self-skipping gate honestly. All of these exit 0 when the hardware they need is
# absent, so without this ctest would count green rows for runs that measured nothing and still
# print "100% tests passed" — the difference between a suite that is green and one that is green
# *because nothing ran*. SKIP_REGULAR_EXPRESSION leaves the skip mechanics alone: the row becomes
# ***Skipped and ctest lists it under "The following tests did not run". Three families:
#
#   - the two Python launcher gates, which need >= 2 CUDA devices;
#   - the GPU-only C++ tests, whose markers read "SKIP (no CUDA device)";
#   - the COMPOP_GPU=1 sweep variants. Without a device the engine takes its CPU fallback,
#     matches the reference energy and passes, so a gate that exists to prove the device path
#     would go green on a machine that never ran it. test_compop_sweep therefore checks for a
#     device when the environment asks for one.
#
# Safe against false positives: "SKIP:" is printed only on the skip paths, never during a real run.
# Not the compop_ooc* gates, despite sharing the pattern — test_compop_ooc unsets COMPOP_GPU in its
# own main(), so it is a CPU determinism gate by construction with no device claim to break.
#
# A fourth family, through mpi_gate.py: every multi-rank gate can skip for a launcher reason as
# well as a hardware one — no usable mpirun, or (for the *_multinode gates) no second node in the
# allocation. That is why compop_sweep_mpi2 and compop_ooc_mpi2 appear here: their only self-skip
# is the launcher's.
set_tests_properties(
  pyscf_dmrgci_mpi2
  pyscf_dmrgci_mpi2_large
  twogpu_2rank
  nccl_masked_2rank
  pyscf_dmrgci_multinode
  pyscf_dmrgci_multinode_small
  twogpu_multinode
  compop_sweep_mpi2
  compop_ooc_mpi2
  compop_gpu
  compop_gpu_renorm
  gpu_resident
  compop_rdm_gpu
  compop_sweep_gpu
  compop_sweep_gpu_rolling
  compop_sweep_gpu_mpi2
  compop_sweep_gpu_devred_mpi2
  compop_sweep_gpu_slabmix_mpi2
  compop_sweep_gpu_handback_mpi2
  compop_sweep_gpu_davdist_mpi2
  compop_sweep_gpu_np6
  parentless_grow_2rank
  compop_sweep_ssplit_mpi2
  compop_sweep_gpu_ssplit_mpi2
  compop_sweep_gpu_ssplit_np4
  PROPERTIES
    SKIP_REGULAR_EXPRESSION
      "SKIP:"
)

# One GPU per rank: the device a rank takes when the caller chose none, and the layout faults the
# engine raises on (comm/gpu_layout.hpp). Needs no device and no second rank.
add_executable(test_compop_gpu_layout test_compop_gpu_layout.cpp)
target_link_libraries(test_compop_gpu_layout PRIVATE compop)
add_test(NAME compop_gpu_layout COMMAND test_compop_gpu_layout)

# What the session does with its inputs: the noise schedule leaves the final sweep clean, the
# spin-traced RDMs are the sums of the spin blocks, and above one rank every rank takes rank 0's
# integrals (restricted and unrestricted) and a disagreement about the active space raises on all.
add_executable(test_compop_session_inputs test_compop_session_inputs.cpp)
target_link_libraries(test_compop_session_inputs PRIVATE compop)
add_test(
  NAME compop_session_inputs
  COMMAND
    test_compop_session_inputs ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)
set_tests_properties(
  compop_session_inputs
  PROPERTIES
    ENVIRONMENT
      "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)
add_test(
  NAME compop_session_inputs_mpi2
  COMMAND
    ${COMPOP_MPI_GATE} --np 2 --timeout 300 --
    $<TARGET_FILE:test_compop_session_inputs>
    ${CMAKE_CURRENT_SOURCE_DIR}/data/h4_sto3g.fcidump
)
set_tests_properties(
  compop_session_inputs_mpi2
  PROPERTIES
    ENVIRONMENT
      "${COMPOP_MPI_ENV}"
    SKIP_REGULAR_EXPRESSION
      "SKIP:"
)
