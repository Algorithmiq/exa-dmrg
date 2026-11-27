target_sources(
  compop
  PUBLIC
    FILE_SET headers
      TYPE HEADERS
      FILES
        basis.hpp
        block_matrix.hpp
        blocksparse.hpp
        blockvec.hpp
        coupled.hpp
        explicit_su2.hpp
        fcidump.hpp
        full_hamiltonian.hpp
        linalg.hpp
        matrix.hpp
        operand_id.hpp
        quantum_number.hpp
        reorder.hpp
        site.hpp
        site_su2.hpp
        state_block.hpp
        symmetry.hpp
        wigner.hpp
)
