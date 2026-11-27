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

# ruff: noqa: INP001
"""Run clang-tidy on the C++ sources of `cpp/`, one process per source, in parallel.

`just clang-tidy [FILE ...]` runs this script after it configures the CMake preset
`cpp-tests`, whose compile commands it reads. The bindings need nanobind, so they aren't
in them.

Without files, every source of `cpp/` is analyzed. With files, the sources among them
are, and a header among them selects the sources that include it directly: a header that
only other headers include is analyzed through none. The findings stay in the files given
(`--line-filter`). Empty arguments are ignored: the `clang-tidy` job of `qa.yml` passes
the changed files one per line.

The script prints the sources it analyzes, then the output of each clang-tidy, in the
order of the sources. It exits with the first nonzero exit code of clang-tidy, if any.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUILD_DIR = Path("build/cpp-tests")
HEADER_SUFFIXES = (".h", ".hpp", ".inl")
# the include roots: a header is included by its path below one of them
INCLUDE_ROOTS = (Path("cpp/include"), Path("cpp/src"), Path("cpp"))


def read_database() -> list[dict[str, str]]:
    """Return the compile commands of the preset `cpp-tests`."""
    return json.loads((BUILD_DIR / "compile_commands.json").read_text(encoding="utf-8"))


def include_names(header: Path) -> set[str]:
    """Return the names that an `#include` of the header may use.

    Its path below an include root, and its file name, for an include from its own directory.
    """
    names = {header.name}
    for root in INCLUDE_ROOTS:
        if header.is_relative_to(root.resolve()):
            names.add(header.relative_to(root.resolve()).as_posix())
    return names


def includes_any(source: Path, names: set[str]) -> bool:
    """Whether the source includes, directly, a header by one of the names."""
    for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and "include" in stripped:
            included = stripped.split("include", 1)[1].strip().strip('"<>')
            if included in names:
                return True
    return False


def select_sources(database: list[dict[str, str]], names: list[str]) -> list[str]:
    """Return the sources of `cpp/` in the compile commands to analyze for the files given."""
    cpp = Path("cpp").resolve()
    files = {Path(name).resolve() for name in names}
    headers = [path for path in files if path.suffix in HEADER_SUFFIXES]
    header_names = (
        set().union(*(include_names(h) for h in headers)) if headers else set()
    )
    compiled = {Path(entry["file"]).resolve(): entry["file"] for entry in database}
    return sorted(
        name
        for path, name in compiled.items()
        if path.is_relative_to(cpp)
        and (
            not files
            or path in files
            or (header_names and includes_any(path, header_names))
        )
    )


def openmp_header_arguments(database: list[dict[str, str]]) -> list[str]:
    """Return the arguments that let clang-tidy find the omp.h of GCC, if it compiled.

    GCC keeps omp.h in its own include directory, which the clang-tidy of PyPI doesn't search.
    That directory also has GCC's builtin headers, which clang can't read: the search path gets
    a directory with a link to omp.h alone.
    """
    entry = database[0]
    compiler = (
        entry["arguments"][0]
        if "arguments" in entry
        else shlex.split(entry["command"])[0]
    )
    found = Path(
        subprocess.run(
            [compiler, "-print-file-name=include/omp.h"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    )
    # a compiler without the file prints the name back
    if not found.is_absolute() or not found.is_file():
        return []
    include = (BUILD_DIR / "clang-tidy-include").resolve()
    include.mkdir(exist_ok=True)
    link = include / "omp.h"
    link.unlink(missing_ok=True)
    link.symlink_to(found)
    return ["--extra-arg=-isystem" + str(include)]


def clang_tidy_command(database: list[dict[str, str]], names: list[str]) -> list[str]:
    """Return the clang-tidy command, without the source, for the files given."""
    # no colors: the problem matcher of qa.yml can't read them
    command = ["clang-tidy", "-p", str(BUILD_DIR), "--quiet", "--use-color=false"]
    if names:
        filters = [{"name": name} for name in names]
        command.append("--line-filter=" + json.dumps(filters))
    # the clang-tidy of PyPI doesn't find the standard library of macOS
    if sys.platform == "darwin":
        sdk = subprocess.run(
            ["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=True
        ).stdout.strip()
        command += ["--extra-arg=-isysroot", "--extra-arg=" + sdk]
    return command + openmp_header_arguments(database)


def main(argv: list[str]) -> int:
    """Analyze the sources for the files given in `argv`, and return the exit code."""
    names = [name for name in argv if name]
    database = read_database()
    sources = select_sources(database, names)
    if not sources:
        sys.stdout.write("No source of the compile commands to analyze\n")
        return 0
    sys.stdout.write("\n".join(sources) + "\n")
    sys.stdout.flush()
    command = clang_tidy_command(database, names)

    def analyze(source: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*command, source], capture_output=True, text=True, check=False
        )

    exit_code = 0
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        # each output whole, in the order of the sources, as soon as it is there
        for result in pool.map(analyze, sources):
            sys.stdout.write(result.stdout)
            sys.stdout.flush()
            sys.stderr.write(result.stderr)
            sys.stderr.flush()
            exit_code = exit_code or result.returncode
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
