#!/usr/bin/env bash
# The tests of a CUDA wheel on a machine with a GPU: the wheel in a new environment, with MPICH
# from PyPI and the test group, then the fast tests and a two-rank run. build-dist.yml runs it on
# the T4 runners; on a GPU node, it tests a wheel the same way.
#
# usage: test-gpu-wheel.sh <directory with the wheel>
set -euo pipefail

wheels="${1:?usage: test-gpu-wheel.sh <directory with the wheel>}"
project="$(cd "$(dirname "$0")/../.." && pwd)"

nvidia-smi
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
uv venv --quiet "$scratch/venv"
python="$scratch/venv/bin/python"
# the wheel file itself: a release on an index could outrank a development version
uv pip install --quiet --python "$python" "$wheels"/*.whl "${GPU_DMRG_TEST_MPI:-mpich}" \
  --group "$project/pyproject.toml:test"
uv pip list --python "$python"
"$python" -c "from mpi4py import MPI; print(MPI.Get_library_version())"

cd "$project"
"$python" - <<'EOF'
import gpu_dmrg

print("GPUs:", gpu_dmrg.gpu_device_count())
assert gpu_dmrg.gpu_device_count() > 0, "the wheel sees no GPU"
EOF
"$python" -m pytest tests -m "not slow" -p no:cacheprovider -o log_cli=true
"$scratch/venv/bin/mpiexec" -n 2 "$python" tests/comm_self_mpi.py
