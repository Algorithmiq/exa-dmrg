#!/usr/bin/env bash
# Install ccache's static Linux build, signed by its maintainers, into PREFIX/bin (/usr/local by
# default). The ccache action runs it on the Linux runners, and tools/cibw/install-deps.sh in
# cibuildwheel's container: one version, so the runner can read and trim what the container
# wrote. The checksums are of the archives that minisign verified against ccache's key
# (https://ccache.dev/download.html); a new version needs both checked again.
set -euo pipefail

version=4.14.4
case "$(uname -m)" in
  x86_64) sha256=0bc8e7d2f7f23a9c31d824955d51e6b61eb4ffbe32ae2615696769d87c3a07a2 ;;
  aarch64) sha256=9d0232495e07dc10ba498b33a3650db339b8970ed022f254af6d8270250be490 ;;
  *)
    echo "install-ccache.sh: no ccache build for $(uname -m)" >&2
    exit 1
    ;;
esac

prefix="${1:-/usr/local}"
name="ccache-$version-linux-$(uname -m)-musl-static"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

curl -fsSL --retry 3 -o "$tmp/ccache.tar.gz" \
  "https://github.com/ccache/ccache/releases/download/v$version/$name.tar.gz"
echo "$sha256  $tmp/ccache.tar.gz" | sha256sum --check --quiet
tar -xzf "$tmp/ccache.tar.gz" -C "$tmp"
install -D -m 0755 "$tmp/$name/ccache" "$prefix/bin/ccache"
"$prefix/bin/ccache" --version | head -n 1
