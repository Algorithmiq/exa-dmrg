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

"""The check of the manylinux image of OpenBLAS (tools/cibw/check_manylinux_pin.py)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "cibw" / "check_manylinux_pin.py"

X86 = "sha256:" + "a" * 64
ARM = "sha256:" + "b" * 64
OTHER = "sha256:" + "c" * 64
REF = "f" * 40

CFG = f"""
[x86_64]
manylinux2014 = quay.io/pypa/manylinux2014_x86_64@{OTHER}  # 2026.10.26-1
manylinux_2_28 = quay.io/pypa/manylinux_2_28_x86_64@{X86}  # 2026.10.26-1
[i686]
manylinux_2_28 = quay.io/pypa/manylinux_2_28_i686@{OTHER}  # 2026.10.26-1
[aarch64]
manylinux_2_28 = quay.io/pypa/manylinux_2_28_aarch64@{ARM}  # 2026.10.26-1
"""


def _load():
    spec = importlib.util.spec_from_file_location("check_manylinux_pin", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(SCRIPT.exists(), "a checkout with tools/cibw")
class TestParsing(unittest.TestCase):
    def setUp(self):
        self.module = _load()

    def test_the_action_ref_is_the_one_commit_of_the_workflow(self):
        workflow = f"uses: pypa/cibuildwheel@{REF}  # v4.3.5\n" * 2
        self.assertEqual(self.module.action_ref(workflow), REF)

    def test_no_commit_or_two_commits_are_an_error(self):
        for workflow in (
            "uses: pypa/cibuildwheel@v4\n",
            f"uses: pypa/cibuildwheel@{REF}\nuses: pypa/cibuildwheel@{'e' * 40}\n",
        ):
            with self.subTest(workflow=workflow), self.assertRaises(ValueError):
                self.module.action_ref(workflow)

    def test_the_pinned_digests_are_those_of_manylinux_2_28(self):
        self.assertEqual(
            self.module.pinned_digests(CFG), {"x86_64": X86, "aarch64": ARM}
        )

    def test_the_script_of_the_project_has_both_digests(self):
        digests = self.module.script_digests(
            self.module.SCRIPT.read_text(encoding="utf-8")
        )
        self.assertEqual(set(digests), {"x86_64", "aarch64"})

    def test_a_different_or_missing_digest_is_a_mismatch(self):
        pinned = {"x86_64": X86, "aarch64": ARM}
        self.assertEqual(self.module.mismatches(pinned, pinned), [])
        problems = self.module.mismatches(pinned, {"x86_64": OTHER})
        self.assertEqual(len(problems), 2)
        self.assertIn(OTHER, problems[0])
        self.assertIn("nothing", problems[1])


@unittest.skipUnless(SCRIPT.exists(), "a checkout with tools/cibw")
class TestMain(unittest.TestCase):
    def setUp(self):
        self.module = _load()

    def _main(self, script):
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = CFG.encode()
        err = io.StringIO()
        with (
            mock.patch.object(self.module, "action_ref", return_value=REF),
            mock.patch.object(
                self.module.urllib.request, "urlopen", return_value=response
            ),
            mock.patch.object(self.module.Path, "read_text", return_value=script),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(err),
        ):
            self.module.main()
        return err.getvalue()

    def test_matching_digests_pass(self):
        script = f"  x86_64) digest={X86} ;;\n  aarch64) digest={ARM} ;;\n"
        self.assertEqual(self._main(script), "")

    def test_a_stale_digest_exits_with_an_error(self):
        script = f"  x86_64) digest={OTHER} ;;\n  aarch64) digest={ARM} ;;\n"
        with self.assertRaises(SystemExit) as raised:
            self._main(script)
        self.assertEqual(raised.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
