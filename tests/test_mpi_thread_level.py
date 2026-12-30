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

"""The thread level mpi4py initializes MPI with, and the warning about MPI_THREAD_MULTIPLE.

The import tests run in a fresh interpreter, where nothing has imported mpi4py yet. None of them
initializes MPI: a stand-in module takes the place of ``mpi4py.MPI``.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import types

import mpi4py
import pytest

from exa_dmrg import launch

_VAR = "MPI4PY_RC_THREAD_LEVEL"


def _after_import(before: str = "", **env: str) -> str:
    """Return ``mpi4py.rc``'s own thread level after ``import exa_dmrg``, or "default"."""
    code = (
        "import sys, types\n"
        f"{before}\n"
        "import exa_dmrg, mpi4py\n"
        "print(vars(mpi4py.rc).get('thread_level', 'default'))\n"
    )
    environ = {k: v for k, v in os.environ.items() if k != _VAR} | env
    run = subprocess.run(  # noqa: S603 -- this interpreter, running a literal in this file
        [sys.executable, "-c", code],
        env=environ,
        capture_output=True,
        text=True,
        check=True,
    )
    return run.stdout.strip().splitlines()[-1]


def test_import_asks_for_funneled():
    code = "import exa_dmrg, mpi4py, sys; print('mpi4py.MPI' in sys.modules, mpi4py.rc.thread_level)"
    environ = {k: v for k, v in os.environ.items() if k != _VAR}
    run = subprocess.run(  # noqa: S603 -- this interpreter, running a literal in this file
        [sys.executable, "-c", code],
        env=environ,
        capture_output=True,
        text=True,
        check=True,
    )
    # the import sets the level and initializes no MPI
    assert run.stdout.split() == ["False", "funneled"]


def test_import_keeps_the_variable():
    assert _after_import(**{_VAR: "serialized"}) == "default"


def test_import_keeps_the_level_of_the_user():
    assert (
        _after_import("import mpi4py; mpi4py.rc.thread_level = 'multiple'")
        == "multiple"
    )


def test_import_after_mpi4py_mpi_changes_nothing():
    stand_in = "sys.modules['mpi4py.MPI'] = types.ModuleType('mpi4py.MPI')"
    assert _after_import(stand_in) == "default"


def _mpi(
    *,
    level: int = 3,
    library: str = "Open MPI v5.0.9",
    rank: int = 0,
    initialized: bool = True,
) -> types.SimpleNamespace:
    """Return a stand-in for ``mpi4py.MPI`` with the thread level, library and rank given."""
    return types.SimpleNamespace(
        THREAD_MULTIPLE=3,
        Is_initialized=lambda: initialized,
        Is_finalized=lambda: False,
        Query_thread=lambda: level,
        Get_library_version=lambda: library,
        COMM_WORLD=types.SimpleNamespace(Get_rank=lambda: rank),
    )


@pytest.fixture
def use_mpi(monkeypatch, caplog):
    """Install a stand-in ``mpi4py.MPI``, with the thread level mpi4py's default."""
    monkeypatch.delenv(_VAR, raising=False)
    if "thread_level" in vars(mpi4py.rc):
        monkeypatch.delattr(mpi4py.rc, "thread_level")
    caplog.set_level(logging.DEBUG, logger=launch.__name__)
    launch._warn_thread_multiple.cache_clear()

    def install(mpi: types.SimpleNamespace) -> None:
        monkeypatch.setitem(sys.modules, "mpi4py.MPI", mpi)
        monkeypatch.setattr(mpi4py, "MPI", mpi, raising=False)

    yield install
    launch._warn_thread_multiple.cache_clear()


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_warns_once_for_open_mpi_with_thread_multiple(use_mpi, caplog):
    use_mpi(_mpi())
    launch._check_thread_level()
    launch._check_thread_level()
    (message,) = _warnings(caplog)
    # the bare message: the application's logging adds the time and the level
    assert message.startswith("Open MPI runs with MPI_THREAD_MULTIPLE")
    assert message.endswith("Set MPI4PY_RC_THREAD_LEVEL=funneled.")


@pytest.mark.parametrize(
    "mpi",
    [
        _mpi(level=1),  # MPI_THREAD_FUNNELED
        _mpi(library="MPICH Version: 4.2.0"),
        _mpi(rank=1),
        _mpi(initialized=False),
    ],
    ids=["funneled", "mpich", "rank-1", "not-initialized"],
)
def test_no_warning(use_mpi, caplog, mpi):
    use_mpi(mpi)
    launch._check_thread_level()
    assert _warnings(caplog) == []


def test_no_warning_when_the_user_chose_multiple(use_mpi, caplog, monkeypatch):
    use_mpi(_mpi())
    monkeypatch.setenv(_VAR, "multiple")
    launch._check_thread_level()
    assert _warnings(caplog) == []


@pytest.mark.usefixtures("use_mpi")
def test_no_check_before_mpi4py_mpi_is_imported(caplog, monkeypatch):
    monkeypatch.delitem(sys.modules, "mpi4py.MPI", raising=False)
    launch._check_thread_level()
    # importing mpi4py.MPI would initialize MPI
    assert "mpi4py.MPI" not in sys.modules
    assert _warnings(caplog) == []
