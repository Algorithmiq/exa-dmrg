#!/usr/bin/env bash
# cibuildwheel test-command: once per MPI variant of the extension, each against that family's MPI
# from PyPI, in cibuildwheel's test environment, the fast tests or a smoke test, then a two-rank
# run. Without a GPU, the CUDA wheels run the tests on the host.
#
# EXA_DMRG_WHEEL_TESTS picks the tests: `full` (the default, a release's and the nightly run's) runs
# the fast tests every time; `short` (the other runs of build.yml) runs them once per wheel and MPI
# family, on the oldest Python, and the smoke test on the newer ones, which test the same abi3 wheel. A CUDA wheel runs them against
# Open MPI only, as its GPU test does, and the smoke test against MPICH.
set -euo pipefail

project="${1:?usage: run-tests.sh <project>}"
cd "$project"

tests="${EXA_DMRG_WHEEL_TESTS:-full}"
variant="${EXA_DMRG_WHEEL_VARIANT:-cpu}"
case "$tests" in
  full | short) ;;
  *)
    echo "EXA_DMRG_WHEEL_TESTS is full or short, not $tests" >&2
    exit 2
    ;;
esac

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

# the oldest Python is the one of the abi3 tag (wheel.py-api)
oldest="$(python - <<'EOF'
import sys
import tomllib

with open("pyproject.toml", "rb") as f:
    api = tomllib.load(f)["tool"]["scikit-build"]["wheel"]["py-api"]
print(int(api == f"cp{sys.version_info[0]}{sys.version_info[1]}"))
EOF
)"

bin="$(dirname "$(command -v python)")"
for mpi in mpich openmpi; do
  suite=1
  if [[ "$tests" == short ]]; then
    if [[ "$oldest" != 1 || ("$variant" != cpu && "$mpi" != openmpi) ]]; then
      suite=0
    fi
  fi
  echo "::group::$( ((suite)) && echo tests || echo smoke test) of the $variant wheel against $mpi from PyPI"
  install "$mpi"
  python - "$mpi" <<'EOF'
import sys

import exa_dmrg._core as core

assert f"_core.{sys.argv[1]}." in core.__file__, core.__file__
print("exa_dmrg._core:", core.__file__)
EOF
  OMP_NUM_THREADS=3 python tools/cibw/check_blas.py
  if ((suite)); then
    python -m pytest tests -m "not slow" -n logical --dist loadscope -p no:cacheprovider
  else
    # the package and its MPI variants, and two small solves on the host
    python -m pytest tests/test_package.py tests/test_mpi_abi.py tests/test_host_paths.py \
      -p no:cacheprovider
  fi
  "$bin/mpiexec" -n 2 python tests/comm_self_mpi.py
  uninstall "$mpi"
  echo "::endgroup::"
done
