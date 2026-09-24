"""Packaging regressions: root metadata, install rules, and import surfaces."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


class RootPyproject(unittest.TestCase):
    def test_root_pyproject_uses_scikit_build_core_and_optional_scf_extra(self):
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

        self.assertEqual(data["build-system"]["build-backend"], "scikit_build_core.build")
        self.assertIn("scikit-build-core>=0.11", data["build-system"]["requires"])
        self.assertIn("nanobind>=2.0", data["build-system"]["requires"])
        self.assertNotIn("dependencies", data["project"])
        self.assertEqual(
            data["project"]["optional-dependencies"]["scf"],
            ["mpi4py", "numpy", "pyscf>=2.5", "scipy"],
        )
        self.assertFalse((ROOT / "python" / "pyproject.toml").exists())

    def test_cmake_installs_extensions_and_python_sources(self):
        text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("install(TARGETS _dmrg_mpo _dmrg_qops", text)
        self.assertIn("install(DIRECTORY python/gpu_dmrg", text)
        self.assertIn("install(FILES python/gpu_dmrg_scf.py", text)


class LazyImports(unittest.TestCase):
    def test_import_gpu_dmrg_and_shim_without_numpy_or_pyscf(self):
        script = """
import builtins
import sys

real_import = builtins.__import__

def guarded(name, *args, **kwargs):
    if name == "numpy" or name.startswith("numpy.") or name == "pyscf" or name.startswith("pyscf."):
        raise RuntimeError(f"unexpected import: {name}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded
import gpu_dmrg
import gpu_dmrg_scf
assert "gpu_dmrg.scf" not in sys.modules
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(ROOT / "python"), env.get("PYTHONPATH", "")) if p
        )
        res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)  # noqa: S603
        self.assertEqual(res.returncode, 0, res.stderr)
