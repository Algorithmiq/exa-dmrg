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
are, and a header among them selects the sources nearest to it in the include graph of
`cpp/`: those that include it directly, or else those that include it through the fewest
other headers. A header that no source includes selects every source. The findings stay in
the files given (`--line-filter`). Empty arguments are ignored: the `clang-tidy` job of
`qa.yml` passes the changed files one per line.

The script prints the sources it analyzes, then the output of each clang-tidy, in the
order of the sources. It exits with the first nonzero exit code of clang-tidy, if any.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUILD_DIR = Path("build/cpp-tests")
HEADER_SUFFIXES = (".h", ".hpp", ".inl")
# the files whose includes make the include graph
PROJECT_SUFFIXES = (*HEADER_SUFFIXES, ".cpp", ".cc", ".cxx", ".cu", ".cuh")
# an `#include` line, with a comment after it or not
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[">]', re.MULTILINE)
# the include roots: a header is included by its path below one of them
INCLUDE_ROOTS = (Path("cpp/include"), Path("cpp/src"), Path("cpp"))


def read_database() -> list[dict[str, str]]:
    """Return the compile commands of the preset `cpp-tests`."""
    return json.loads((BUILD_DIR / "compile_commands.json").read_text(encoding="utf-8"))


def includes(path: Path) -> list[str]:
    """Return the names that the file includes, in its `#include` lines."""
    return INCLUDE.findall(path.read_text(encoding="utf-8", errors="replace"))


def resolve(
    name: str, includer: Path, roots: list[Path], files: set[Path]
) -> Path | None:
    """Return the file among `files` that an `#include` names, or None for another one.

    The directory of the includer first, then the include roots, as the compiler looks. The
    paths are absolute and normalized: the lookup needs no file system call.
    """
    for directory in (includer.parent, *roots):
        candidate = Path(os.path.normpath(directory / name))
        if candidate in files:
            return candidate
    return None


def include_graph(files: list[Path]) -> dict[Path, set[Path]]:
    """Map each of the files that the others include to the ones that include it.

    The paths are absolute and resolved.
    """
    roots = [root.resolve() for root in INCLUDE_ROOTS]
    known = set(files)
    includers: dict[Path, set[Path]] = {}
    for path in files:
        for name in includes(path):
            included = resolve(name, path, roots, known)
            if included is not None:
                includers.setdefault(included, set()).add(path)
    return includers


def nearest_sources(
    header: Path, includers: dict[Path, set[Path]], sources: set[Path]
) -> set[Path]:
    """Return the sources that include the header through the fewest other headers.

    A breadth-first walk up the include graph, one level of includers at a time, that stops at
    the first level with a source: every source there sees the whole header. Empty when no
    source includes the header.
    """
    seen = {header}
    level = {header}
    while level:
        above = set().union(*(includers.get(path, set()) for path in level)) - seen
        found = above & sources
        if found:
            return found
        seen |= above
        level = above
    return set()


def select_sources(database: list[dict[str, str]], names: list[str]) -> list[str]:
    """Return the sources of `cpp/` in the compile commands to analyze for the files given."""
    cpp = Path("cpp").resolve()
    compiled = {
        path: entry["file"]
        for entry in database
        if (path := Path(entry["file"]).resolve()).is_relative_to(cpp)
    }
    files = {Path(name).resolve() for name in names}
    if not files:
        return sorted(compiled.values())
    selected = files & compiled.keys()
    headers = [path for path in files if path.suffix in HEADER_SUFFIXES]
    if headers:
        project = [path for path in cpp.rglob("*") if path.suffix in PROJECT_SUFFIXES]
        includers = include_graph(project)
        sources = set(compiled)
        for header in headers:
            selected |= nearest_sources(header, includers, sources) or sources
    return sorted(compiled[path] for path in selected)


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
