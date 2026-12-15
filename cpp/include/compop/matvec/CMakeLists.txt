target_sources(
  compop
  PUBLIC
    FILE_SET headers
      TYPE HEADERS
      FILES
        budget.hpp
        compiler.hpp
        estimate.hpp
        executor.hpp
        expander.hpp
        gemm_dump.hpp
        matvec.hpp
        plan.hpp
        psi_layout.hpp
        schedule.hpp
        term_cost.hpp
        windows.hpp
)
