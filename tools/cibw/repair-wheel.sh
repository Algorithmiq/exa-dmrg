#!/usr/bin/env bash
# cibuildwheel repair-wheel-command: vendor the libraries the wheel needs as usual, but never MPI,
# and never the CUDA libraries. Each MPI variant keeps a bare dependency on its ABI family's
# libmpi, the one mpi4py loads at run time; a CUDA wheel loads the CUDA libraries from NVIDIA's
# wheels, through the RPATHs of cpp/bindings/CMakeLists.txt. check_wheel.py audits the result.
set -euo pipefail

dest_dir="${1:?usage: repair-wheel.sh <dest_dir> <wheel>}"
wheel="${2:?usage: repair-wheel.sh <dest_dir> <wheel>}"

case "$(uname)" in
  Linux)
    auditwheel repair \
      --exclude libmpi.so.12 --exclude libmpi.so.40 \
      --exclude 'libcublas*.so.*' --exclude 'libcudart.so.*' --exclude 'libcusolver.so.*' \
      --exclude 'libcusparse.so.*' --exclude 'libnvJitLink.so.*' --exclude 'libnccl.so.*' \
      -w "$dest_dir" "$wheel"
    ;;
  Darwin)
    # delocate resolves @rpath names only through each binary's own LC_RPATHs and fails on the
    # MPI libraries (they live in per-ABI prefixes, not on those rpaths) before --exclude
    # applies; check_wheel.py checks each variant's MPI dependency afterwards.
    # --no-sanitize-rpaths keeps the MPI search directories (Homebrew, MacPorts, /usr/local)
    delocate-wheel -v --require-archs "$(uname -m)" \
      --ignore-missing-dependencies --no-sanitize-rpaths \
      --exclude libmpi.12.dylib --exclude libpmpi.12.dylib --exclude libmpi.40.dylib \
      -w "$dest_dir" "$wheel"
    ;;
  *)
    echo "repair-wheel.sh: unsupported platform $(uname)" >&2
    exit 1
    ;;
esac

# The ABI list comes from the same variable that selected what to build
abis="$(printf '%s' "${EXA_DMRG_MPI_ABIS:?EXA_DMRG_MPI_ABIS is not set}" | tr ';' '\n' | cut -d= -f1 | paste -sd, -)"
# `python` is cibuildwheel's build interpreter: manylinux's system python3 is too old
python "$(dirname "$0")/check_wheel.py" --abis "$abis" \
  --variant "${EXA_DMRG_WHEEL_VARIANT:-cpu}" "$dest_dir"/*.whl
