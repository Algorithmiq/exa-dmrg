#!/usr/bin/env bash
# Smoke test of an image of gpu-dmrg, on a host without a GPU or a network fabric: the
# package imports the extension of the image's Open MPI, Open MPI and UCX have their CUDA
# components (which load only with a GPU driver, so the files are checked), and two ranks talk
# through mpirun.
#
#     tools/container/smoke-test.sh <image>
#
# From the root of the repository: the two-rank run is tests/comm_self_mpi.py.
set -euo pipefail

image="$1"

docker run --rm \
  --volume "$PWD/tests:/tests:ro" \
  --env OMPI_ALLOW_RUN_AS_ROOT=1 \
  --env OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
  "$image" \
  bash -euo pipefail -c '
    python - <<"PY"
import gpu_dmrg
import gpu_dmrg._core as core

print("gpu_dmrg", gpu_dmrg.__version__, "from", core.__file__)
assert ".openmpi." in core.__file__, "the image has Open MPI: _core.openmpi must load"
PY
    ls /usr/local/openmpi/lib/openmpi/mca_accelerator_cuda.so
    ls /usr/local/ucx/lib/ucx/libuct_cuda.so /usr/local/ucx/lib/ucx/libuct_cuda_gdrcopy.so
    ucx_info -v
    python -c "import nvidia.nccl, pathlib; print(\"NCCL:\", sorted(pathlib.Path(nvidia.nccl.__path__[0], \"lib\").glob(\"libnccl*\")))"
    pip list 2>/dev/null | grep -E "^(gpu-dmrg|nvidia-nccl|mpi4py)"
    mpirun --oversubscribe -np 2 python -u /tests/comm_self_mpi.py
  '
