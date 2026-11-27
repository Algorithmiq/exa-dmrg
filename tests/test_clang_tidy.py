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

"""The sources that `just clang-tidy` analyzes for the files given (tools/clang_tidy.py)."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "clang_tidy.py"

# path: content. b.hpp includes a.hpp, c.hpp only b.hpp includes, orphan.hpp nobody
TREE = {
    "cpp/include/compop/x/a.hpp": "int a();\n",
    "cpp/include/compop/x/b.hpp": '#include "compop/x/a.hpp"\n#include "compop/x/c.hpp"\n',
    "cpp/include/compop/x/c.hpp": "int c();\n",
    "cpp/include/compop/x/orphan.hpp": "int orphan();\n",
    "cpp/src/compop/x/local.hpp": "int local();\n",
    "cpp/src/compop/x/one.cpp": '#include <vector>\n#include "compop/x/b.hpp"\n',
    "cpp/src/compop/x/two.cpp": (
        '  #  include "compop/x/a.hpp"  // a() and more\n#include "local.hpp"\n'
    ),
}
ONE = "cpp/src/compop/x/one.cpp"
TWO = "cpp/src/compop/x/two.cpp"


def _load():
    spec = importlib.util.spec_from_file_location("clang_tidy", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(SCRIPT.exists(), "a checkout with tools/")
class TestSelectSources(unittest.TestCase):
    def setUp(self):
        self.select_sources = _load().select_sources
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        for name, content in TREE.items():
            path = Path(directory.name) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        self.addCleanup(os.chdir, Path.cwd())
        # the script works from the root of the repository
        os.chdir(directory.name)
        self.database = [{"file": ONE}, {"file": TWO}]

    def select(self, *names):
        return self.select_sources(self.database, list(names))

    def test_without_files_every_source(self):
        self.assertEqual(self.select(), [ONE, TWO])

    def test_a_source_selects_itself(self):
        self.assertEqual(self.select(TWO), [TWO])

    def test_an_include_with_a_comment_counts(self):
        # two.cpp includes a.hpp directly, one.cpp only through b.hpp
        self.assertEqual(self.select("cpp/include/compop/x/a.hpp"), [TWO])

    def test_an_include_from_the_directory_of_the_includer(self):
        self.assertEqual(self.select("cpp/src/compop/x/local.hpp"), [TWO])

    def test_a_header_that_only_headers_include_selects_the_sources_above_them(self):
        self.assertEqual(self.select("cpp/include/compop/x/c.hpp"), [ONE])

    def test_a_header_that_no_source_includes_selects_every_source(self):
        self.assertEqual(self.select("cpp/include/compop/x/orphan.hpp"), [ONE, TWO])

    def test_the_selections_of_the_files_add_up(self):
        self.assertEqual(
            self.select("cpp/include/compop/x/c.hpp", "cpp/src/compop/x/local.hpp"),
            [ONE, TWO],
        )


if __name__ == "__main__":
    unittest.main()
