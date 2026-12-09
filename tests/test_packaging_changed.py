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

"""The decision of build.yml to build the wheels (tools/cibw/packaging_changed.py)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "cibw" / "packaging_changed.py"

PYPROJECT = """
[project]
name = "exa_dmrg"
dependencies = ["numpy"]

[tool.cibuildwheel]
build = ["cp311-*"]

[dependency-groups]
cu12 = ["nvidia-nccl-cu12>=2.18"]
cu13 = ["nvidia-nccl-cu13>=2.27"]

[tool.ruff]
line-length = 88
"""


def _load():
    spec = importlib.util.spec_from_file_location("packaging_changed", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(SCRIPT.exists(), "a checkout with tools/cibw")
class TestWheelInputsChanged(unittest.TestCase):
    def setUp(self):
        self.changed = _load().wheel_inputs_changed

    def test_code_that_test_yml_covers_builds_no_wheel(self):
        paths = ["cpp/src/compop/sweep/driver.cpp", "src/exa_dmrg/pyscf/fcisolver.py"]
        self.assertFalse(self.changed(paths, PYPROJECT, PYPROJECT))

    def test_the_inputs_of_the_wheel_build_build_the_wheels(self):
        for path in (
            "tools/cibw/repair-wheel.sh",
            "cmake/MPIVariants.cmake",
            "CMakeLists.txt",
            "cpp/CMakeLists.txt",
            "cpp/bindings/module.cpp",
            "cpp/src/compop/comm/mpi_layer.cpp",
            "cpp/include/compop/comm/mpi_layer.hpp",
            "src/exa_dmrg/_mpi_abi.py",
            ".github/workflows/build-dist.yml",
            ".github/actions/ccache/action.yml",
        ):
            with self.subTest(path=path):
                self.assertTrue(self.changed([path], PYPROJECT, PYPROJECT))

    def test_pyproject_counts_only_for_its_packaging_tables(self):
        ruff = PYPROJECT.replace("line-length = 88", "line-length = 100")
        self.assertFalse(self.changed(["pyproject.toml"], PYPROJECT, ruff))
        for old, new in (
            ('["numpy"]', '["numpy", "scipy"]'),
            ('["cp311-*"]', '["cp311-*", "cp314-*"]'),
            ("nccl-cu12>=2.18", "nccl-cu12>=2.19"),
            ("nccl-cu13>=2.27", "nccl-cu13>=2.28"),
        ):
            with self.subTest(new=new):
                self.assertTrue(
                    self.changed(
                        ["pyproject.toml"], PYPROJECT, PYPROJECT.replace(old, new)
                    )
                )

    def test_a_new_pyproject_builds_the_wheels(self):
        self.assertTrue(self.changed(["pyproject.toml"], None, PYPROJECT))


def _main(module, base, head):
    """Run the script's main on base...head, return what it prints on stdout and stderr."""
    out, err = io.StringIO(), io.StringIO()
    with (
        mock.patch.object(sys, "argv", ["packaging_changed.py", base, head]),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        module.main()
    return out.getvalue(), err.getvalue()


def _git(repo, *args):
    # git from the PATH, on a temporary repository
    return subprocess.run(  # noqa: S603
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@unittest.skipUnless(SCRIPT.exists(), "a checkout with tools/cibw")
class TestMain(unittest.TestCase):
    def setUp(self):
        self.module = _load()

    def test_a_failing_git_diff_builds_the_wheels_and_warns(self):
        with mock.patch.object(self.module, "_git", return_value=None):
            out, err = _main(self.module, "base", "head")
        self.assertEqual(out.strip(), "wheels=true")
        self.assertIn("::warning::", err)

    def test_a_file_moved_out_of_the_bindings_counts_by_its_old_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-q")
            (repo / "cpp" / "bindings").mkdir(parents=True)
            (repo / "cpp" / "bindings" / "extra.cpp").write_text(
                "int f() { return 1; }\n"
            )
            _git(repo, "add", "-A")
            _git(repo, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "base")
            base = _git(repo, "rev-parse", "HEAD")
            _git(repo, "mv", "cpp/bindings/extra.cpp", "cpp/extra.cpp")
            _git(repo, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "move")
            head = _git(repo, "rev-parse", "HEAD")
            with contextlib.chdir(repo):
                out, _ = _main(self.module, base, head)
        self.assertEqual(out.strip(), "wheels=true")


if __name__ == "__main__":
    unittest.main()
