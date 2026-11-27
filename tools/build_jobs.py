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

# ruff: noqa: INP001, T201

"""The size of a CUDA build's Ninja job pool, from the memory the build may use.

CMakeLists.txt runs it at every configure of a CUDA build, with the build's interpreter
(GPU_DMRG_CUDA_BUILD_JOBS=0, the default):

    python tools/build_jobs.py --job-mib <MiB>

and reads its one line, ``jobs=<n> usable_mib=<M> limit_mib=<L>``. `M` is the
memory the build may use: the smallest of the host's ``MemAvailable`` and, for
the memory cgroup of this process and every cgroup above it, its limit minus its
usage, the usage less the inactive file pages its ``memory.stat`` reports (page
cache the kernel reclaims first; the active cache still counts, so the figure
errs low). `L` is the smallest
of those limits (``none`` when no cgroup has one), and `n` is ``M // job_mib``,
at least one. A figure that cannot be read is left out with a warning on stderr;
when none can be read, the script exits with status 1 and CMake sizes the pool
without it.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

MIB = 1 << 20
# cgroup v1 reports "no limit" as 2**63 - 1 rounded down to a page; anything this large is no limit.
NO_LIMIT = 1 << 60


@dataclass
class Usable:
    """The memory a build may use, in bytes, and why."""

    usable: int | None = None  #: the smallest figure read; None when none could be read
    limit: int | None = None  #: the smallest cgroup limit; None without one
    warnings: list[str] = field(default_factory=list)  #: what could not be read


def mem_available(meminfo: str) -> int | None:
    """Return ``MemAvailable`` in bytes.

    Args:
        meminfo: the text of ``/proc/meminfo``.

    Returns:
        The host's available memory, or None when the text has no such line.
    """
    match = re.search(r"^MemAvailable:\s+(\d+) kB$", meminfo, flags=re.MULTILINE)
    return None if match is None else int(match.group(1)) * 1024


def memory_cgroup(proc_cgroup: str) -> tuple[int, str] | None:
    """Return the cgroup version and path that hold this process's memory controller.

    Args:
        proc_cgroup: the text of ``/proc/self/cgroup``.

    Returns:
        ``(1, path)`` for a cgroup v1 hierarchy with the ``memory`` controller,
        else ``(2, path)`` for the unified hierarchy, else None. A hybrid system
        binds the controller to v1, so v1 wins.
    """
    unified = None
    for line in proc_cgroup.splitlines():
        hierarchy, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        if "memory" in controllers.split(","):
            return 1, path
        if hierarchy == "0" and not controllers:
            unified = (2, path)
    return unified


def _unescape(field_text: str) -> str:
    """Undo mountinfo's octal escapes (a space is written as a backslash and 040)."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field_text)


def cgroup_mount(mountinfo: str, version: int) -> tuple[str, str] | None:
    """Return the root and the mount point of the memory cgroup hierarchy.

    Args:
        mountinfo: the text of ``/proc/self/mountinfo``.
        version: 1 for the v1 hierarchy with the ``memory`` controller, 2 for
            the unified one.

    Returns:
        ``(root, mount point)``: the hierarchy's path that the mount shows at
        its mount point, and where; None when it is not mounted.
    """
    for line in mountinfo.splitlines():
        before, sep, after = line.partition(" - ")
        fields, tail = before.split(), after.split()
        if not sep or len(fields) < 5 or len(tail) < 3:
            continue
        fstype, super_options = tail[0], tail[2].split(",")
        if (version == 1 and fstype == "cgroup" and "memory" in super_options) or (
            version == 2 and fstype == "cgroup2"
        ):
            return _unescape(fields[3]), _unescape(fields[4])
    return None


def cgroup_directories(mount_point: str, root: str, path: str) -> list[Path]:
    """Return the directories of a cgroup and of every cgroup above it in the mount.

    Args:
        mount_point: where the hierarchy is mounted.
        root: the hierarchy's path shown at the mount point.
        path: the cgroup's path in the hierarchy.

    Returns:
        The cgroup's directory first, then each parent up to the mount point;
        empty when the cgroup lies outside what the mount shows.
    """
    if root == "/":
        relative = path
    elif path == root or path.startswith(root.rstrip("/") + "/"):
        relative = path[len(root.rstrip("/")) :]
    else:
        return []
    top = Path(mount_point)
    leaf = top / relative.lstrip("/")
    return [leaf, *[parent for parent in leaf.parents if parent.is_relative_to(top)]]


def _inactive_file(stat: str | None, version: int) -> int:
    """The inactive file pages of a ``memory.stat`` in bytes; 0 when it gives none.

    cgroup v1's usage counts its children, so its hierarchical ``total_inactive_file``
    is the matching figure; cgroup v2's ``inactive_file`` is hierarchical already.
    """
    name = "total_inactive_file" if version == 1 else "inactive_file"
    match = re.search(rf"^{name} (\d+)$", stat or "", flags=re.MULTILINE)
    return 0 if match is None else int(match.group(1))


def _number(text: str | None) -> int | None:
    """A cgroup file's first number; None for "max", an unreadable file or no number."""
    if text is None or not text.strip() or not text.split()[0].isdigit():
        return None
    return int(text.split()[0])


def cgroup_usable(
    directories: list[Path], version: int, read: Callable[[Path], str | None]
) -> Usable:
    """Return the smallest limit minus usage, and the smallest limit, of the given cgroups.

    Args:
        directories: the cgroup's directory, then its parents up to the mount
            point (as `cgroup_directories` gives them).
        version: 1 (``memory.limit_in_bytes``, ``memory.usage_in_bytes`` and the
            leaf's ``hierarchical_memory_limit``, which also covers parents the
            mount does not show) or 2 (``memory.max``, ``memory.current``); each
            usage less the inactive file pages of the same cgroup's
            ``memory.stat``.
        read: returns a file's text, or None when it cannot be read.

    Returns:
        The figures in bytes, None where no cgroup has a limit; a warning per
        limited cgroup whose usage could not be read, and per cgroup below the
        mount point whose limit could not be read.
    """
    limit_name, usage_name = (
        ("memory.limit_in_bytes", "memory.usage_in_bytes")
        if version == 1
        else ("memory.max", "memory.current")
    )
    out = Usable()
    figures: list[tuple[int, int]] = []  # (limit, headroom)
    for depth, directory in enumerate(directories):
        limit_text = read(directory / limit_name)
        if limit_text is None:
            # The unified hierarchy's root has no memory.max.
            if depth < len(directories) - 1:
                out.warnings.append(f"cannot read {directory / limit_name}")
            continue
        limit = _number(limit_text)
        if limit is None or limit >= NO_LIMIT:
            continue
        usage = _number(read(directory / usage_name))
        if usage is None:
            out.warnings.append(f"cannot read {directory / usage_name}")
            continue
        usage -= _inactive_file(read(directory / "memory.stat"), version)
        figures.append((limit, max(0, limit - usage)))
    if version == 1 and directories:
        stat = read(directories[0] / "memory.stat") or ""
        match = re.search(
            r"^hierarchical_memory_limit (\d+)$", stat, flags=re.MULTILINE
        )
        usage = _number(read(directories[0] / usage_name))
        if usage is not None:
            usage -= _inactive_file(stat, version)
        if match is not None and int(match.group(1)) < NO_LIMIT and usage is not None:
            figures.append((int(match.group(1)), max(0, int(match.group(1)) - usage)))
    if figures:
        out.limit = min(limit for limit, _ in figures)
        out.usable = min(headroom for _, headroom in figures)
    return out


def usable_memory(
    meminfo: str | None,
    proc_cgroup: str | None,
    mountinfo: str | None,
    read: Callable[[Path], str | None],
) -> Usable:
    """Return the memory this process may use: the host's available memory and its cgroups' room.

    Args:
        meminfo: the text of ``/proc/meminfo``, or None when unreadable.
        proc_cgroup: the text of ``/proc/self/cgroup``, or None.
        mountinfo: the text of ``/proc/self/mountinfo``, or None.
        read: returns a cgroup file's text, or None when it cannot be read.

    Returns:
        The smallest figure and the smallest cgroup limit in bytes, with a
        warning per figure left out.
    """
    out = Usable()
    available = None if meminfo is None else mem_available(meminfo)
    if available is None:
        out.warnings.append("cannot read MemAvailable from /proc/meminfo")
    cgroup = None if proc_cgroup is None else memory_cgroup(proc_cgroup)
    mount = (
        None
        if cgroup is None or mountinfo is None
        else cgroup_mount(mountinfo, cgroup[0])
    )
    if cgroup is None or mount is None:
        out.warnings.append(
            "cannot find this process's memory cgroup; its limits are not applied"
        )
        rooms = Usable()
    else:
        directories = cgroup_directories(mount[1], mount[0], cgroup[1])
        if not directories:
            out.warnings.append(
                f"the memory cgroup {cgroup[1]} lies outside its mount {mount[1]}"
            )
        rooms = cgroup_usable(directories, cgroup[0], read)
    out.warnings += rooms.warnings
    out.limit = rooms.limit
    known = [figure for figure in (available, rooms.usable) if figure is not None]
    out.usable = min(known) if known else None
    return out


def build_jobs(usable_mib: int, job_mib: int) -> int:
    """Return how many build jobs of `job_mib` fit in `usable_mib`, never fewer than one.

    Args:
        usable_mib: the memory the build may use, in MiB.
        job_mib: the memory one job may reach, in MiB.

    Returns:
        ``usable_mib // job_mib``, at least one.
    """
    return max(1, usable_mib // job_mib)


def _read(path: Path) -> str | None:
    """A file's text, or None when it cannot be read."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def main() -> int:
    """Print the pool's line; 1 when no figure could be read."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--job-mib", type=int, required=True, help="memory one job may reach, in MiB"
    )
    args = parser.parse_args()
    found = usable_memory(
        _read(Path("/proc/meminfo")),
        _read(Path("/proc/self/cgroup")),
        _read(Path("/proc/self/mountinfo")),
        _read,
    )
    for warning in found.warnings:
        print(f"build_jobs.py: {warning}", file=sys.stderr)
    if found.usable is None:
        return 1
    usable_mib = found.usable // MIB
    limit_mib = "none" if found.limit is None else str(found.limit // MIB)
    jobs = build_jobs(usable_mib, args.job_mib)
    print(f"jobs={jobs} usable_mib={usable_mib} limit_mib={limit_mib}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
