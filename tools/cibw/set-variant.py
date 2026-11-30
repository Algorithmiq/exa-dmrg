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

"""Turn the project into one of its CUDA wheels, in cibuildwheel's copy of the project.

    python tools/cibw/set-variant.py cu12

The CUDA wheels are packages of their own, gpu-dmrg-cu12 and gpu-dmrg-cu13, which install the
same `gpu_dmrg` and depend on NVIDIA's wheels of the CUDA libraries: the dependency group of the
same name in pyproject.toml, which uv.lock and the license check know. A package's name can't
come from the build, so this rewrites pyproject.toml: the name, the dependencies and the `gpu`
extra.
Run it on a copy only (cibuildwheel's Linux container has one): git is told to ignore the change,
so that setuptools-scm still reads the version of a clean tree.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

# the cupy of each variant, for the `gpu` extra; the CUDA libraries are its dependency group
VARIANTS = {"cu12": "cupy-cuda12x", "cu13": "cupy-cuda13x"}


def rewrite(text: str, variant: str) -> str:
    """Return pyproject.toml's text for the CUDA wheel ``variant``.

    Args:
        text: The text of pyproject.toml.
        variant: cu12 or cu13.

    Returns:
        The text with the name, the dependencies and the ``gpu`` extra of the variant.
    """
    group = tomllib.loads(text).get("dependency-groups", {}).get(variant)
    if not group:
        msg = f"set-variant.py: pyproject.toml has no dependency group {variant!r}"
        raise SystemExit(msg)
    added = "".join(f'  "{requirement}",\n' for requirement in group)
    replacements = [
        (r'^name = "gpu_dmrg"$', f'name = "gpu-dmrg-{variant}"'),
        (r"^dependencies = \[\n", f"dependencies = [\n{added}"),
        (r'^gpu = \["cupy-cuda12x[^"]*"\]$', f'gpu = ["{VARIANTS[variant]}"]'),
    ]
    for pattern, replacement in replacements:
        text, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
        if count != 1:
            msg = f"set-variant.py: pyproject.toml has no line matching {pattern!r}"
            raise SystemExit(msg)
    return text


def main() -> None:
    """Rewrite pyproject.toml of the project in the current directory."""
    variant = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if variant == "cpu":
        return
    if variant not in VARIANTS:
        msg = f"set-variant.py: the variant is {variant!r}: cpu, {', '.join(VARIANTS)}"
        raise SystemExit(msg)
    path = Path("pyproject.toml")
    path.write_text(
        rewrite(path.read_text(encoding="utf-8"), variant), encoding="utf-8"
    )
    subprocess.run(
        ["git", "update-index", "--assume-unchanged", "pyproject.toml"], check=True
    )


if __name__ == "__main__":
    main()
