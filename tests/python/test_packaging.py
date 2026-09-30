"""Packaging: the root metadata, the lazy package import, and what an install serves."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PACKAGE = ROOT / "python" / "gpu_dmrg"

# Runs outside the checkout with no PYTHONPATH, so it sees what the environment installed and
# not the source tree conftest.py puts on sys.path.
_PROBE = """
import json
import sys
from importlib import metadata
from pathlib import Path

try:
    dist = metadata.distribution("gpu-dmrg")
except metadata.PackageNotFoundError:
    print("null")
    sys.exit()
url = json.loads(dist.read_text("direct_url.json") or "{}")
import _dmrg_mpo
import _dmrg_qops
import gpu_dmrg
import gpu_dmrg.utils

try:
    import gpu_dmrg.scf
    import gpu_dmrg_scf
except ImportError:
    shim = None
else:
    shim = gpu_dmrg_scf is gpu_dmrg.scf
print(json.dumps({
    "editable": url.get("dir_info", {}).get("editable", False),
    "package": gpu_dmrg.__file__,
    "modules": sorted(p.name for p in Path(gpu_dmrg.__file__).parent.glob("*.py")),
    "build_dir": gpu_dmrg.utils._sibling_build_dir(),
    "extensions": [_dmrg_qops.__file__, _dmrg_mpo.__file__],
    "site": str(dist.locate_file("")),
    "shim": shim,
}))
"""


def _run(script: str, **env: str) -> subprocess.CompletedProcess[str]:
    base = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    with tempfile.TemporaryDirectory() as cwd:
        return subprocess.run(  # noqa: S603
            [sys.executable, "-c", script], cwd=cwd, env=base | env, capture_output=True, text=True, check=False
        )


class RootPyproject(unittest.TestCase):
    def test_the_root_is_the_one_install_surface(self):
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

        self.assertEqual(data["build-system"]["build-backend"], "scikit_build_core.build")
        self.assertEqual(data["project"]["dependencies"], ["numpy"])
        self.assertIn("pyscf>=2.5", data["project"]["optional-dependencies"]["scf"])
        self.assertFalse((ROOT / "python" / "pyproject.toml").exists())


class LazyImports(unittest.TestCase):
    def test_import_gpu_dmrg_without_the_scf_extra(self):
        script = """
import builtins
import sys

real_import = builtins.__import__

def guarded(name, *args, **kwargs):
    if name.split(".")[0] in {"mpi4py", "pyscf", "scipy"}:
        raise RuntimeError(f"unexpected import: {name}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded
import gpu_dmrg
assert "gpu_dmrg.scf" not in sys.modules
"""
        res = _run(script, PYTHONPATH=str(ROOT / "python"))
        self.assertEqual(res.returncode, 0, res.stderr)


class InstalledPackage(unittest.TestCase):
    """What `pip install` put in this environment. Skips when gpu-dmrg is not installed."""

    info: dict

    @classmethod
    def setUpClass(cls):
        res = _run(_PROBE)
        if res.returncode != 0:
            raise AssertionError(res.stderr)
        info = json.loads(res.stdout)
        if info is None:
            raise unittest.SkipTest("gpu-dmrg is not installed in this environment")
        cls.info = info

    def test_an_editable_install_serves_this_checkout(self):
        if not self.info["editable"]:
            self.skipTest("not an editable install")
        self.assertEqual(Path(self.info["package"]), PACKAGE / "__init__.py")
        self.assertEqual(Path(self.info["build_dir"]), ROOT / "build")

    def test_a_wheel_install_carries_every_module(self):
        if self.info["editable"]:
            self.skipTest("an editable install")
        self.assertNotEqual(Path(self.info["package"]).parent, PACKAGE)
        self.assertEqual(self.info["modules"], sorted(p.name for p in PACKAGE.glob("*.py")))

    def test_the_extensions_come_from_the_install(self):
        for path in map(Path, self.info["extensions"]):
            self.assertEqual(path.parent, Path(self.info["site"]), path)

    def test_gpu_dmrg_scf_is_gpu_dmrg_dot_scf(self):
        if self.info["shim"] is None:
            self.skipTest("the scf extra is not installed")
        self.assertTrue(self.info["shim"])


if __name__ == "__main__":
    unittest.main()
