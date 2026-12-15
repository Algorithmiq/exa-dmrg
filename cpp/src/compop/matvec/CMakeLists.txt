target_sources(
  compop
  PRIVATE
    budget.cpp
    chains.cpp
    comp_plan.cpp
    compiler.cpp
    estimate.cpp
    expand_su2.cpp
    expand_u1.cpp
    gemm_dump.cpp
    host_exec.cpp
    matvec.cpp
    panels.cpp
    plan_hash.cpp
    psi_layout.cpp
    reach.cpp
    row_forming.cpp
    schedule.cpp
    term_cost.cpp
    windows.cpp
)

target_sources(
  compop
  PRIVATE
    FILE_SET private_headers
      TYPE HEADERS
      FILES
        comp_internal.hpp
        diagonal_internal.hpp
)
