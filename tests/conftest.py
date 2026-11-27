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

"""Make `_common` importable however pytest is invoked.

The package under test, with its compiled extension `gpu_dmrg._core`, comes from the project
environment (`just build`); only the shared helpers of this directory need a path.
"""

from __future__ import annotations

import os
import sys

import pytest

# One thread for the BLAS and the OpenMP of pyscf, before any of them is loaded: get_h1eff is not
# byte-reproducible under threads, and some cells sit near the boundary of two basins.
# test_engine_gates.py asks for threads where it watches that.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
# On macOS, block2's wheel carries its own libomp, and the engine links another one: the second
# to start aborts the process unless it is allowed. Linux wheels share the system's runtime.
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


# GPU_DMRG_RSS_REPORT=1: the resident memory of this process before and after each test, as
# pyscf measures it (lib.current_memory, which its CASSCF compares with max_memory), and a summary
# at the end. For a run in one process: under pytest-xdist the workers keep their own records.
_RSS_REPORT = os.environ.get("GPU_DMRG_RSS_REPORT") == "1"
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
