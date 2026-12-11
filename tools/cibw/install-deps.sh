#!/usr/bin/env bash
# cibuildwheel before-all on Linux (a manylinux_2_28 container, AlmaLinux 8): the libraries the
# engine links, and for a CUDA wheel (EXA_DMRG_WHEEL_VARIANT=cu12 or cu13) the CUDA compiler and
# the headers and libraries of cuBLAS, cuSOLVER and NCCL. The wheel doesn't bundle the CUDA
# libraries: it loads them from NVIDIA's wheels (repair-wheel.sh excludes them).
set -euo pipefail

variant="${EXA_DMRG_WHEEL_VARIANT:-cpu}"

dnf install -y -q dnf-plugins-core
# openblas-devel is in PowerTools. The wheels link the OpenMP build of OpenBLAS (libopenblaso.so,
# the OPENBLAS_LIB of [tool.cibuildwheel.linux.environment]): libopenblas.so is single-threaded, and
# the engine threads BLAS around its large LAPACK calls
dnf config-manager --set-enabled powertools
dnf install -y -q openblas-devel openblas-openmp

# ccache, when CI caches the compilations: the version of the runner (.github/actions/ccache),
# which prints the statistics and trims the cache after the build
if [[ "${CMAKE_CXX_COMPILER_LAUNCHER:-}" == ccache ]]; then
  bash "$(dirname "$0")/../../.github/actions/ccache/install-ccache.sh"
fi

case "$variant" in
  cpu) exit 0 ;;
  # the last CUDA 12, and the first CUDA 13: the oldest driver that runs it (R580) runs the wheel.
  # NCCL is built for the newest CUDA of the major only: its header is the same for each.
  cu12) cuda=12-9 ;;
  cu13) cuda=13-0 ;;
  *)
    echo "install-deps.sh: EXA_DMRG_WHEEL_VARIANT is '$variant': cpu, cu12 or cu13" >&2
    exit 1
    ;;
esac

# NVIDIA's repository of the platform: sbsa is aarch64 servers, Grace (GH200) included
case "$(uname -m)" in
  x86_64) repo=x86_64 ;;
  aarch64) repo=sbsa ;;
  *)
    echo "install-deps.sh: the CUDA wheels are built for x86_64 and aarch64 only" >&2
    exit 1
    ;;
esac
dnf config-manager --add-repo \
  "https://developer.download.nvidia.com/compute/cuda/repos/rhel8/$repo/cuda-rhel8.repo"
dnf install -y -q \
  "cuda-nvcc-$cuda" \
  "cuda-cudart-devel-$cuda" \
  "libcublas-devel-$cuda" \
  "libcusolver-devel-$cuda" \
  "libnccl-devel-*+cuda${cuda%%-*}.*"
/usr/local/cuda/bin/nvcc --version
