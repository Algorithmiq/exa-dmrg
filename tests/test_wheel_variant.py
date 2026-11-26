"""The rewrite of pyproject.toml for the CUDA wheels (tools/cibw/set-variant.py)."""

from __future__ import annotations

import importlib.util
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "cibw" / "set-variant.py"


def _load():
    spec = importlib.util.spec_from_file_location("set_variant", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(SCRIPT.exists(), "a checkout with tools/cibw")
class TestRewrite(unittest.TestCase):
    def setUp(self):
        self.set_variant = _load()
        self.text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        if tomllib.loads(self.text)["project"]["name"] != "gpu_dmrg":
            # cibuildwheel's copy of a CUDA wheel's project, which set-variant.py rewrote
            self.skipTest("pyproject.toml is already a CUDA wheel's")

    def test_each_cuda_wheel_is_a_package_of_its_own(self):
        for variant, cupy in (("cu12", "cupy-cuda12x"), ("cu13", "cupy-cuda13x")):
            with self.subTest(variant=variant):
                project = tomllib.loads(self.set_variant.rewrite(self.text, variant))[
                    "project"
                ]
                self.assertEqual(project["name"], f"gpu-dmrg-{variant}")
                self.assertIn(
                    f"nvidia-nccl-{variant}", " ".join(project["dependencies"])
                )
                self.assertIn(
                    "cuda-toolkit[cublas,cudart,cusolver]", project["dependencies"][0]
                )
                self.assertEqual(project["optional-dependencies"]["gpu"], [cupy])

    def test_the_rest_stays(self):
        before = tomllib.loads(self.text)
        after = tomllib.loads(self.set_variant.rewrite(self.text, "cu12"))
        self.assertEqual(
            after["project"]["dependencies"][2:], before["project"]["dependencies"]
        )
        self.assertEqual(after["tool"], before["tool"])

    def test_a_pyproject_it_does_not_know_stops_the_build(self):
        with self.assertRaises(SystemExit):
            self.set_variant.rewrite('name = "other"\n', "cu12")


if __name__ == "__main__":
    unittest.main()
