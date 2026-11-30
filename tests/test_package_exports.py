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

"""The engine names of the package: `from exa_dmrg import Dmrg` and the module functions.

The package forwards them to the compiled extension and imports it on first use, so that
`import exa_dmrg` works without a built extension.

Needs no GPU, no MPI and no `_core`: the extension is replaced by a stand-in.
"""

import subprocess
import sys
import types
import unittest
from unittest import mock

import exa_dmrg


class EngineNames(unittest.TestCase):
    def test_names_are_forwarded_to_the_extension(self):
        stand_in = types.SimpleNamespace(
            **{name: object() for name in exa_dmrg._ENGINE_NAMES}
        )
        with mock.patch.dict(sys.modules, {"exa_dmrg._core": stand_in}):
            for name in exa_dmrg._ENGINE_NAMES:
                self.assertIs(getattr(exa_dmrg, name), getattr(stand_in, name))

    def test_names_are_listed(self):
        self.assertLessEqual(set(exa_dmrg._ENGINE_NAMES), set(dir(exa_dmrg)))

    def test_no_name_hides_a_package_attribute(self):
        self.assertFalse(set(exa_dmrg._ENGINE_NAMES) & set(vars(exa_dmrg)))

    def test_unknown_name_raises_attribute_error(self):
        with self.assertRaises(AttributeError):
            _ = exa_dmrg.no_such_name

    def test_importing_the_package_does_not_import_the_extension(self):
        code = "import sys, exa_dmrg; sys.exit('_core' in sys.modules)"
        path = [p for p in sys.path if p]
        env = {"PYTHONPATH": ":".join(path)}
        run = subprocess.run([sys.executable, "-c", code], env=env, check=False)  # noqa: S603
        self.assertEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
