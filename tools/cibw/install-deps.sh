#!/usr/bin/env bash
# cibuildwheel before-all on Linux (a manylinux_2_28 container, AlmaLinux 8): the libraries the
# engine links, and for a CUDA wheel (GPU_DMRG_WHEEL_VARIANT=cu12 or cu13) the CUDA compiler and
# the headers and libraries of cuBLAS, cuSOLVER and NCCL. The wheel doesn't bundle the CUDA
# libraries: it loads them from NVIDIA's wheels (repair-wheel.sh excludes them).
set -euo pipefail

variant="${GPU_DMRG_WHEEL_VARIANT:-cpu}"

dnf install -y -q dnf-plugins-core
# openblas-devel is in PowerTools
dnf config-manager --set-enabled powertools
dnf install -y -q openblas-devel

case "$variant" in
  cpu) exit 0 ;;
  # the last CUDA 12, and the first CUDA 13: the oldest driver that runs it (R580) runs the wheel.
  # NCCL is built for the newest CUDA of the major only: its header is the same for each.
  cu12) cuda=12-9 ;;
  cu13) cuda=13-0 ;;
  *)
    echo "install-deps.sh: GPU_DMRG_WHEEL_VARIANT is '$variant': cpu, cu12 or cu13" >&2
    exit 1
    ;;
esac

if [[ "$(uname -m)" != x86_64 ]]; then
  echo "install-deps.sh: the CUDA wheels are built for x86_64 only" >&2
  exit 1
fi
dnf config-manager --add-repo \
  https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
dnf install -y -q \
  "cuda-nvcc-$cuda" \
  "cuda-cudart-devel-$cuda" \
  "libcublas-devel-$cuda" \
  "libcusolver-devel-$cuda" \
  "libnccl-devel-*+cuda${cuda%%-*}.*"
/usr/local/cuda/bin/nvcc --version
