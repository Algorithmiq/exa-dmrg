#!/usr/bin/env bash
# cibuildwheel before-all on Linux: OpenBLAS in <prefix>. It's the OpenMP build, which the engine
# needs to thread BLAS around its large LAPACK calls, with the kernels of the CPUs of DYNAMIC_LIST,
# which OpenBLAS picks from at run time. AlmaLinux 8's OpenBLAS is 0.3.15, older than Sapphire
# Rapids and generic on aarch64.
#
# With EXA_DMRG_OPENBLAS_ARCHIVE, it unpacks the archive that openblas-archive.sh made instead of
# building: build-dist.yml builds OpenBLAS once per architecture, not once per wheel.
set -euo pipefail

prefix="${1:?usage: build-openblas.sh <prefix>}"

# Bumping it changes the BLAS and LAPACK of every Linux wheel.
version=0.3.34
sha256=cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed

# auditwheel finds the libraries the wheel needs through the loader's path
register() {
  echo "$prefix/lib" > /etc/ld.so.conf.d/openblas.conf
  ldconfig
}

archive="${EXA_DMRG_OPENBLAS_ARCHIVE:-}"
if [[ -n "$archive" ]]; then
  if [[ ! -f "$archive" ]]; then
    echo "build-openblas.sh: EXA_DMRG_OPENBLAS_ARCHIVE is $archive, which doesn't exist" >&2
    exit 1
  fi
  mkdir -p "$prefix"
  tar -xzf "$archive" -C "$prefix"
  register
  echo "build-openblas.sh: OpenBLAS from $archive"
  exit 0
fi

# The CPUs of the EuroHPC machines, and a fallback for older ones. OpenBLAS adds the baseline
# (PRESCOTT, ARMV8) to the list, and gives a CPU whose kernels aren't in the list those of the
# nearest one that is.
#   x86_64: HASWELL, for the CPUs with AVX2 older than the others; ZEN, AMD Zen 2 and 3 (MeluXina,
#   Karolina, Vega, Discoverer, Deucalion, LUMI); SKYLAKEX, Intel Skylake to Ice Lake (Leonardo's
#   Booster); COOPERLAKE, the CPUs with AVX512-BF16, which are AMD Zen 4 and newer too (Alice
#   Recoque); SAPPHIRERAPIDS, with AMX (Leonardo's DCGP, MareNostrum 5).
#   aarch64: NEOVERSEN1, for Neoverse N1 and Ampere Altra, and the SVE cores on a kernel without SVE;
#   NEOVERSEV1 (Rhea1, JUPITER's Cluster); NEOVERSEN2, whose kernels OpenBLAS gives the Neoverse
#   V2 and V3 too (Grace: JUPITER's Booster, MareNostrum 5, Daedalus); A64FX (Deucalion). The older
#   cores (Cortex-A57 to A76, ThunderX2) get the generic ARMV8 kernels.
case "$(uname -m)" in
  x86_64)
    target=PRESCOTT
    cpus="HASWELL ZEN SKYLAKEX COOPERLAKE SAPPHIRERAPIDS"
    ;;
  aarch64)
    target=ARMV8
    cpus="NEOVERSEN1 NEOVERSEV1 NEOVERSEN2 A64FX"
    ;;
  *)
    echo "build-openblas.sh: the wheels are built for x86_64 and aarch64 only" >&2
    exit 1
    ;;
esac

src="$(mktemp -d)"
# the manylinux_2_28 image has curl 7.61, without --retry-all-errors
curl -fsSL --retry 5 --retry-delay 5 --retry-connrefused -o "$src/openblas.tar.gz" \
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
register
