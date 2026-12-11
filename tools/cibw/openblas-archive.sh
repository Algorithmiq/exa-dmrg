#!/usr/bin/env bash
# Builds OpenBLAS with build-openblas.sh in the manylinux_2_28 image of this machine's
# architecture, the image of the Linux wheels, and packs the prefix into <archive>.
# build-dist.yml runs it once per architecture, and the wheel jobs unpack the archive in
# cibuildwheel's container (EXA_DMRG_OPENBLAS_ARCHIVE). The image is the latest one, not the one
# cibuildwheel pins: both have the glibc and the GCC toolset of manylinux_2_28.
set -euo pipefail

archive="${1:?usage: openblas-archive.sh <archive>}"
mkdir -p "$(dirname "$archive")"
out="$(cd "$(dirname "$archive")" && pwd)"
name="$(basename "$archive")"
project="$(cd "$(dirname "$0")/../.." && pwd)"
# macOS calls aarch64 arm64
machine="$(uname -m)"
[[ "$machine" == arm64 ]] && machine=aarch64

docker run --rm \
  -v "$project:/project:ro" -v "$out:/out" \
  "quay.io/pypa/manylinux_2_28_$machine" \
  bash -c "bash /project/tools/cibw/build-openblas.sh /opt/openblas && tar -czf /out/$name -C /opt/openblas ."
ls -l "$archive"
