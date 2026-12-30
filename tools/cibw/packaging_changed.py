# Copyright 2026 Algorithmiq
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tell build.yml whether a pull request changes what the release wheels are made of.

The C++ and Python code is tested by test.yml, from source. The wheels add their own
inputs: the cibuildwheel scripts, the CMake files, the packaging settings of
pyproject.toml, the per-MPI source and the loader of the MPI variants. Only a change to
one of them builds the wheels on a pull request; the nightly run builds them anyway.

Usage: packaging_changed.py <base> <head>. Prints `wheels=true` or `wheels=false`, for
$GITHUB_OUTPUT. If git can't list the changes (the base not fetched, for example), it warns
and prints `wheels=true`.
"""

from __future__ import annotations

import fnmatch
import subprocess
import sys
import tomllib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

# what the wheel build reads, besides the code that test.yml covers
PATTERNS = (
    ".github/workflows/build.yml",
    ".github/workflows/build-dist.yml",
    ".github/workflows/deploy.yml",
    ".github/actions/ccache/*",
    "tools/cibw/*",
    "cmake/*",
    "CMakeLists.txt",
    "cpp/*CMakeLists.txt",
    "cpp/bindings/*",
    "cpp/src/compop/comm/mpi_layer.cpp",
    # the interface the MPI variants implement
    "cpp/include/compop/comm/mpi_layer.hpp",
    "src/exa_dmrg/__init__.py",
    "src/exa_dmrg/_mpi_abi.py",
)

# the parts of pyproject.toml that the wheel build reads: a change elsewhere (ruff, ty,
# pytest, the development groups) leaves the wheels as they are
PACKAGING_KEYS = (
    ("build-system",),
    ("project",),
    ("tool", "scikit-build"),
    ("tool", "cibuildwheel"),
    ("dependency-groups", "test"),
    # the dependencies of the CUDA wheels (tools/cibw/set-variant.py)
    ("dependency-groups", "cu12"),
    ("dependency-groups", "cu13"),
)


def _packaging(text: str | None) -> list[object]:
    data = tomllib.loads(text) if text is not None else {}
    parts = []
    for keys in PACKAGING_KEYS:
        value: object = data
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        parts.append(value)
    return parts


def wheel_inputs_changed(
    paths: Sequence[str], base_pyproject: str | None, head_pyproject: str | None
) -> bool:
    """Return whether the changed paths, or the packaging tables of pyproject.toml, change.

    Args:
        paths: The files the pull request changes.
        base_pyproject: pyproject.toml at the base, None if absent.
        head_pyproject: pyproject.toml at the head, None if absent.

    Returns:
        True when the wheels should be built.
    """
    if any(fnmatch.fnmatch(path, pattern) for path in paths for pattern in PATTERNS):
        return True
    if "pyproject.toml" in paths:
        return _packaging(base_pyproject) != _packaging(head_pyproject)
    return False


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True
        ).stdout
    except subprocess.CalledProcessError:
        return None


def main() -> None:
    """Compare the pull request's head with its base and print the decision."""
    base, head = sys.argv[1:3]
    # --no-renames: a file moved out of a watched directory counts by its old path too
    diff = _git("diff", "--name-only", "--no-renames", f"{base}...{head}")
    if diff is None:
        print(
            f"::warning::git diff {base}...{head} failed: building the wheels",
            file=sys.stderr,
        )
        changed = True
    else:
        changed = wheel_inputs_changed(
            diff.split(),
            _git("show", f"{base}:pyproject.toml"),
            _git("show", f"{head}:pyproject.toml"),
        )
    print(f"wheels={'true' if changed else 'false'}")


if __name__ == "__main__":
    main()
