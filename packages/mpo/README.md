# mpo: the MPO/MPS engine

An earlier CPU DMRG engine in the style of Block2: a quantum-chemistry MPO built by bipartite
matching (Ren et al. 2020), dense and block-sparse two-site sweeps in SZ symmetry, and the Python
module `_dmrg_mpo`.

It is a separate subproject with its own copy of the numerics it needs (`include/mpo/core`,
namespace `mpo`), so the main engine can change without touching it. Build and test it with

```bash
cmake -S . -B build -DGPU_DMRG_BUILD_MPO=ON
cmake --build build
ctest --test-dir build -L mpo
```

`examples/` holds the Python drivers.
