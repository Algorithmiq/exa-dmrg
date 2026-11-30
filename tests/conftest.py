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

"""Make `_common` importable however pytest is invoked, and keep block2 apart on macOS.

The package under test, with its compiled extension `exa_dmrg._core`, comes from the project
environment (`just build`); only the shared helpers of this directory need a path.

On macOS, block2's wheel carries its own libomp and the engine links another one: the second to
load aborts the process unless `KMP_DUPLICATE_LIB_OK` allows it, which the runtime warns can
give wrong results. So only the modules of `BLOCK2_MODULES` import block2, and on macOS they skip
unless the variable is set. `just test` runs them in a process of their own, with the variable
set; `EXA_DMRG_BLOCK2_TESTS` picks the modules of each process without importing the others:
`exclude` leaves the block2 modules out, `only` keeps just them.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

# One thread for the BLAS and the OpenMP of pyscf, before any of them is loaded: get_h1eff is not
# byte-reproducible under threads, and some cells sit near the boundary of two basins.
# test_engine_gates.py asks for threads where it watches that.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# The test modules that import block2, marked `block2`
BLOCK2_MODULES = frozenset(
    {
        "test_mps_dets_block2.py",
        "test_mps_dets_physics.py",
        "test_mps_overlap_block2.py",
        "test_orbital_reordering.py",
    }
)
_SELECTION = os.environ.get("EXA_DMRG_BLOCK2_TESTS", "")
if _SELECTION not in {"", "exclude", "only"}:
    msg = f"EXA_DMRG_BLOCK2_TESTS is {_SELECTION!r}: exclude, only or unset"
    raise pytest.UsageError(msg)


def _is_block2(path: str) -> bool:
    return Path(path.split("::", maxsplit=1)[0]).name in BLOCK2_MODULES


def pytest_configure(config: pytest.Config) -> None:
    """Drop the paths and node IDs of the modules that this process leaves out."""
    if _SELECTION:
        keep = _SELECTION == "only"
        config.args[:] = [
            arg
            for arg in config.args
            if (not arg.endswith(".py") and "::" not in arg) or _is_block2(arg) == keep
        ]


class _NotImported(pytest.File):
    """A test module that this process leaves out, or skips, without importing it."""

    skip_reason = ""

    def collect(self) -> Iterator[pytest.Item | pytest.Collector]:
        """Skip the module when it has a reason, else collect nothing."""
        if self.skip_reason:
            pytest.skip(self.skip_reason)
        return iter(())


def pytest_pycollect_makemodule(
    module_path: Path, parent: pytest.Collector
) -> pytest.Collector | None:
    """Mark the block2 modules, and leave out the modules that this process doesn't run."""
    block2 = _is_block2(str(module_path))
    if (block2 and _SELECTION == "exclude") or (not block2 and _SELECTION == "only"):
        return _NotImported.from_parent(parent, path=module_path)
    if not block2:
        return None
    if sys.platform == "darwin" and not os.environ.get("KMP_DUPLICATE_LIB_OK"):
        skipped = _NotImported.from_parent(parent, path=module_path)
        skipped.skip_reason = (
            "block2 and the engine load two OpenMP runtimes on macOS: run `just test`, "
            "or set KMP_DUPLICATE_LIB_OK=TRUE"
        )
        return skipped
    module = pytest.Module.from_parent(parent, path=module_path)
    module.add_marker(pytest.mark.block2)
    return module


# EXA_DMRG_RSS_REPORT=1: the resident memory of this process before and after each test, as
# pyscf measures it (lib.current_memory, which its CASSCF compares with max_memory), and a summary
# at the end. For a run in one process: under pytest-xdist the workers keep their own records.
_RSS_REPORT = os.environ.get("EXA_DMRG_RSS_REPORT") == "1"
_rss_records: list[tuple[str, float, float]] = []

if _RSS_REPORT:

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(item: pytest.Item) -> object:
        from pyscf import lib

        before = lib.current_memory()[0]
        try:
            return (yield)
        finally:
            _rss_records.append((item.nodeid, before, lib.current_memory()[0]))

    def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
        if not _rss_records:
            return
        write = terminalreporter.write_line
        terminalreporter.section("resident memory (MB, as pyscf measures it)")
        write(f"start {_rss_records[0][1]:8.0f}   end {_rss_records[-1][2]:8.0f}")
        write("largest growth over one test:")
        by_growth = sorted(_rss_records, key=lambda r: r[2] - r[1], reverse=True)
        for nodeid, before, after in by_growth[:20]:
            write(f"  {after - before:+8.0f} -> {after:8.0f}  {nodeid}")
        write("after the last test of each file:")
        last: dict[str, float] = {}
        for nodeid, _, after in _rss_records:
            last[nodeid.split("::", 1)[0]] = after
        for path, after in last.items():
            write(f"  {after:8.0f}  {path}")
