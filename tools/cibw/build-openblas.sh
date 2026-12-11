#!/usr/bin/env bash
# cibuildwheel before-all on Linux: builds OpenBLAS into <prefix>. It's the OpenMP build, which the
# engine needs to thread BLAS around its large LAPACK calls, with the kernels of the CPUs of
# DYNAMIC_LIST, which OpenBLAS picks from at run time. AlmaLinux 8's OpenBLAS is 0.3.15, older than
# Sapphire Rapids and without the Neoverse kernels on aarch64.
set -euo pipefail

prefix="${1:?usage: build-openblas.sh <prefix>}"

# Bumping it changes the BLAS and LAPACK of every Linux wheel.
version=0.3.34
sha256=cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed

# The CPUs of the HPC sites besides the baseline (TARGET, which OpenBLAS adds to the list): Haswell
# to Sapphire Rapids and AMD Zen on x86_64, the Neoverse cores on aarch64 (Grace is a V2).
case "$(uname -m)" in
  x86_64)
    target=PRESCOTT
    cpus="HASWELL SKYLAKEX COOPERLAKE SAPPHIRERAPIDS ZEN"
    ;;
  aarch64)
    target=ARMV8
    cpus="NEOVERSEN1 NEOVERSEV1 NEOVERSEV2"
    ;;
  *)
    echo "build-openblas.sh: the wheels are built for x86_64 and aarch64 only" >&2
    exit 1
    ;;
esac

src="$(mktemp -d)"
curl -fsSL -o "$src/openblas.tar.gz" \
  "https://github.com/OpenMathLib/OpenBLAS/releases/download/v$version/OpenBLAS-$version.tar.gz"
echo "$sha256  $src/openblas.tar.gz" | sha256sum --check --quiet
tar -xzf "$src/openblas.tar.gz" -C "$src" --strip-components=1

# NUM_THREADS bounds the threads that call OpenBLAS at the same time too: the engine calls it
# from every OpenMP thread, and a node can have a few hundred cores
options=(
  USE_OPENMP=1
  DYNAMIC_ARCH=1
  "DYNAMIC_LIST=$cpus"
  "TARGET=$target"
  NUM_THREADS=512
  NO_AFFINITY=1
  NO_STATIC=1
)
start=$SECONDS
# the libraries only: the default target also builds and runs the tests. The log is mostly
# OpenBLAS's compiler warnings: its end is shown when the build fails
if ! make -C "$src" -j"$(nproc)" "${options[@]}" libs netlib shared > "$src/build.log" 2>&1; then
  tail -n 100 "$src/build.log" >&2
  exit 1
fi
make -C "$src" "${options[@]}" PREFIX="$prefix" install > /dev/null
echo "build-openblas.sh: OpenBLAS $version built in $((SECONDS - start)) s on $(nproc) cores"
rm -rf "$src"

# auditwheel finds the libraries the wheel needs through the loader's path
echo "$prefix/lib" > /etc/ld.so.conf.d/openblas.conf
ldconfig
