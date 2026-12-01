#!/usr/bin/env bash
# The tests of a CUDA wheel on a machine with a GPU: the wheel in a new environment, with Open MPI
# from PyPI and the test group, then the tests and a two-rank run. build-dist.yml runs it on the T4
# runners; on a GPU node, it tests a wheel the same way. EXA_DMRG_WHEEL_TESTS, as in run-tests.sh:
# `full` (the default) runs every test, `short` leaves out the slow ones.
#
# usage: test-gpu-wheel.sh <directory with the wheel>
set -euo pipefail

wheels="${1:?usage: test-gpu-wheel.sh <directory with the wheel>}"
project="$(cd "$(dirname "$0")/../.." && pwd)"

markers=()
case "${EXA_DMRG_WHEEL_TESTS:-full}" in
  full) ;;
  short) markers=(-m "not slow") ;;
  *)
    echo "EXA_DMRG_WHEEL_TESTS is full or short, not $EXA_DMRG_WHEEL_TESTS" >&2
    exit 2
    ;;
esac

nvidia-smi
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
uv venv --quiet "$scratch/venv"
python="$scratch/venv/bin/python"
# the wheel file itself: a release on an index could outrank a development version. Open MPI, not
# MPICH: under MPICH the process grows past PySCF's max_memory over the run (#128)
uv pip install --quiet --python "$python" "$wheels"/*.whl openmpi \
  --group "$project/pyproject.toml:test"
uv pip list --python "$python"

cd "$project"
"$python" - <<'EOF'
import exa_dmrg

print("GPUs:", exa_dmrg.gpu_device_count())
assert exa_dmrg.gpu_device_count() > 0, "the wheel sees no GPU"
EOF
"$python" -m pytest tests ${markers[@]+"${markers[@]}"} -p no:cacheprovider -o log_cli=true
"$scratch/venv/bin/mpiexec" -n 2 "$python" tests/comm_self_mpi.py
