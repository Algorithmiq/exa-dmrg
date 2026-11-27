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

"""The engine's configuration table, the `tuning` dict and docs/content/docs/api.mdx name the same gates."""

from __future__ import annotations

import os
import re
import unittest

from _common import requires_engine_cpu

API_MD = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "docs",
    "content",
    "docs",
    "api.mdx",
)


def _documented() -> dict[str, str]:
    """tuning key -> environment variable, from the gate tables of docs/content/docs/api.mdx."""
    with open(API_MD) as f:
        text = f.read()
    return dict(
        re.findall(
            r"^\| `([a-z_0-9]+)` \| `(COMPOP_[A-Z_0-9]+)` \|", text, re.MULTILINE
        )
    )


@requires_engine_cpu
class ConfigTable(unittest.TestCase):
    def setUp(self):
        from gpu_dmrg import _core

        self.fields = {f["key"]: f for f in _core.config_fields()}

    def test_every_field_is_documented_with_its_environment_name(self):
        documented = _documented()
        self.assertEqual(sorted(documented), sorted(self.fields))
        for key, field in self.fields.items():
            self.assertEqual(documented[key], field["env"], key)

    def test_environment_names_follow_the_key(self):
        for key, field in self.fields.items():
            if key != "prof_level_env":
                self.assertEqual(field["env"], "COMPOP_" + key.upper())

    def test_every_field_is_a_tuning_key(self):
        """An unknown key raises; every listed key is accepted with its own default."""
        import numpy as np

        from gpu_dmrg import _core

        h1 = np.zeros((2, 2))
        g2 = np.zeros((2, 2, 2, 2))
        _core.Dmrg(
            h1,
            g2,
            0.0,
            2,
            0,
            gpu=False,
            tuning={k: f["default"] for k, f in self.fields.items()},
        )
        with self.assertRaises(RuntimeError):
            _core.Dmrg(h1, g2, 0.0, 2, 0, gpu=False, tuning={"no_such_gate": 1})


if __name__ == "__main__":
    unittest.main()
