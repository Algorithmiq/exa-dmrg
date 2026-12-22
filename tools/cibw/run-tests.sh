#!/usr/bin/env bash
# cibuildwheel test-command: the fast tests and a two-rank run, once per MPI variant of the
# extension, each against that family's MPI from PyPI, in cibuildwheel's test environment.
# Without a GPU, the CUDA wheels run the same tests on the host.
set -euo pipefail

project="${1:?usage: run-tests.sh <project> <wheel>}"
cd "$project"

# cibuildwheel makes the test environment with uv when the build frontend is build[uv]
if python -m pip --version > /dev/null 2>&1; then
  install() { python -m pip install --quiet "$@"; }
  uninstall() { python -m pip uninstall --quiet --yes "$@"; }
else
  install() { uv pip install --quiet --python "$(command -v python)" "$@"; }
  uninstall() { uv pip uninstall --quiet --python "$(command -v python)" "$@"; }
fi

# cibuildwheel's Linux container runs as root; Open MPI refuses that without these
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
# Open MPI's shared-memory PMIx store can't attach at its base address in some containers
export PMIX_MCA_gds=hash

bin="$(dirname "$(command -v python)")"
for mpi in mpich openmpi; do
  echo "::group::tests against $mpi from PyPI"
  install "$mpi"
  python - "$mpi" <<'EOF'
import sys

import exa_dmrg._core as core

assert f"_core.{sys.argv[1]}." in core.__file__, core.__file__
print("exa_dmrg._core:", core.__file__)
EOF
  OMP_NUM_THREADS=3 python tools/cibw/check_blas.py
  python -m pytest tests -m "not slow" -n logical --dist loadscope -p no:cacheprovider
  "$bin/mpiexec" -n 2 python tests/comm_self_mpi.py
  uninstall "$mpi"
  echo "::endgroup::"
done
