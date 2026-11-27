#!/usr/bin/env bash
# Test a built CPU wheel against an MPI of the machine, as a user installs it: a new
# environment with the wheel, its dependencies, mpi4py (its wheel, or built from source against
# the machine's MPI) and the extra requirements (an MPI from PyPI, such as impi-rt). Then the
# fast tier of the tests and a two-rank run. build-dist.yml runs it for each MPI it supports, at
# the oldest version and the newest.
#
#     tools/cibw/test-wheel-mpi.sh <wheel directory> <wheel|source> [requirement...]
#
# From the root of the repository; uv makes the environment, with the Python of $PYTHON (3.12).
set -euo pipefail

wheels="${1:?usage: test-wheel-mpi.sh <wheel directory> <wheel|source> [requirement...]}"
mpi4py_mode="${2:?}"
shift 2

scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
venv="$scratch/venv"
uv venv --quiet --python "${PYTHON:-3.12}" "$venv"
python="$venv/bin/python"

# gpu-dmrg from the given wheels only: a release on an index could outrank a development version
uv pip install --python "$python" --no-deps --no-index --find-links "$wheels" gpu-dmrg
mpi4py_args=()
if [[ "$mpi4py_mode" == source ]]; then
  mpi4py_args=(--no-binary mpi4py)
fi
# gpu-dmrg is installed already, so this adds its dependencies
uv pip install --python "$python" ${mpi4py_args[@]+"${mpi4py_args[@]}"} gpu-dmrg "mpi4py==4.1.*" \
  ${@+"$@"} --group pyproject.toml:test
uv pip list --python "$python"

mpiexec="$venv/bin/mpiexec"
if [[ ! -x "$mpiexec" ]]; then
  mpiexec="$(command -v mpiexec)"
fi
export OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
# Older impi-rt wheels keep libfabric in lib/libfabric and give libmpi.so.12 no RUNPATH, leaving
# the loader path to Intel's vars script; newer ones set a RUNPATH and have no such directory.
if [[ -d "$venv/lib/libfabric" ]]; then
  export LD_LIBRARY_PATH="$venv/lib:$venv/lib/libfabric${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export FI_PROVIDER_PATH="$venv/lib/libfabric/prov"
fi

"$python" - <<'PY'
from mpi4py import MPI

import gpu_dmrg._core as core

print(MPI.Get_library_version().splitlines()[0])
print("extension:", core.__file__)
PY
"$python" -m pytest tests -m "not slow" -n logical --dist loadscope -q -p no:cacheprovider
"$mpiexec" -n 2 "$python" -u tests/comm_self_mpi.py
