#!/usr/bin/env bash
# Builds OpenBLAS with build-openblas.sh in the manylinux_2_28 image of this machine's
# architecture, the image of the Linux wheels, and packs the prefix into <archive>.
# build-dist.yml runs it once per architecture, and the wheel jobs unpack the archive in
# cibuildwheel's container (EXA_DMRG_OPENBLAS_ARCHIVE). The image is the one cibuildwheel 4.3.5
# pins (2026.10.26-1, its resources/pinned_docker_images.cfg): update the digests with
# cibuildwheel. build-dist.yml's cache key hashes this script, so a new image builds a new archive.
set -euo pipefail

archive="${1:?usage: openblas-archive.sh <archive>}"
mkdir -p "$(dirname "$archive")"
out="$(cd "$(dirname "$archive")" && pwd)"
name="$(basename "$archive")"
project="$(cd "$(dirname "$0")/../.." && pwd)"
# macOS calls aarch64 arm64
machine="$(uname -m)"
[[ "$machine" == arm64 ]] && machine=aarch64
case "$machine" in
  x86_64) digest=sha256:e0adf18521ad35192df733a6c62d35df7801957d24e0470238aacecfab2188a3 ;;
  aarch64) digest=sha256:a3e02308c822fb6ce0d12248b0c941817ba5e1a1bc9e7bb5929f29c50eaa40a9 ;;
  *)
    echo "openblas-archive.sh: the wheels are built for x86_64 and aarch64 only" >&2
    exit 1
    ;;
esac

docker run --rm \
  -v "$project:/project:ro" -v "$out:/out" \
  "quay.io/pypa/manylinux_2_28_$machine@$digest" \
  bash -c "bash /project/tools/cibw/build-openblas.sh /opt/openblas && tar -czf /out/$name -C /opt/openblas ."
ls -l "$archive"
