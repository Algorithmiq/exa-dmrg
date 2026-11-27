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

"""Audit a repaired wheel: its MPI variants, and how it finds MPI and the CUDA libraries.

    python tools/cibw/check_wheel.py --abis mpich,openmpi --variant cu12 wheelhouse/*.whl

Checks that the wheel has one extension per MPI ABI family and no other; that each links its
family's libmpi and not the other's, and bundles none; and, for a CUDA wheel, that the extensions
link cuBLAS, cuSOLVER and the CUDA runtime, bundle none of the CUDA libraries, and search NVIDIA's
wheels for them. Reads the binaries with readelf on Linux and otool on macOS.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

LIBMPI = {
    "linux": {"mpich": "libmpi.so.12", "openmpi": "libmpi.so.40"},
    "darwin": {"mpich": "libmpi.12.dylib", "openmpi": "libmpi.40.dylib"},
}
CUDA_NEEDED = ("libcublas.so.", "libcusolver.so.", "libcudart.so.")
CUDA_BUNDLED = re.compile(r"lib(cu|nccl|nvJitLink)[A-Za-z]*[-.]")
CUDA_RPATHS = {
    "cu12": ["$ORIGIN/../nvidia/cublas/lib", "$ORIGIN/../nvidia/nccl/lib"],
    "cu13": ["$ORIGIN/../nvidia/cu13/lib", "$ORIGIN/../nvidia/nccl/lib"],
}


def _run(*command: str) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def linked(binary: Path) -> tuple[list[str], list[str]]:
    """Return the libraries ``binary`` links and its library search path.

    Args:
        binary: An extension module.

    Returns:
        The names of the libraries it needs, and its RPATH or RUNPATH entries.
    """
    if sys.platform == "darwin":
        names = [
            line.split()[0]
            for line in _run("otool", "-L", str(binary)).splitlines()[1:]
            if line.strip()
        ]
        rpaths = re.findall(
            r"cmd LC_RPATH\n.*\n\s+path (\S+)", _run("otool", "-l", str(binary))
        )
        return [Path(name).name for name in names], rpaths
    dynamic = _run("readelf", "-d", str(binary))
    names = re.findall(r"\(NEEDED\)\s+Shared library: \[([^]]+)\]", dynamic)
    rpaths = []
    for entry in re.findall(
        r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath): \[([^]]+)\]", dynamic
    ):
        rpaths.extend(entry.split(":"))
    return names, rpaths


def check(root: Path, abis: list[str], variant: str) -> list[str]:
    """Return what is wrong with the unpacked wheel under ``root``.

    Args:
        root: The directory the wheel is unpacked in.
        abis: The MPI ABI families the wheel must have an extension for.
        variant: cpu, cu12 or cu13.

    Returns:
        A message per problem, empty when there is none.
    """
    platform = "darwin" if sys.platform == "darwin" else "linux"
    errors = []
    package = root / "gpu_dmrg"
    cores = {
        path.name.split(".")[1]: path
        for path in package.glob("_core.*")
        if path.suffix in {".so", ".pyd"}
    }
    if sorted(cores) != sorted(abis):
        errors.append(
            f"the extensions are for {sorted(cores)}, expected {sorted(abis)}"
        )
    bundled = [path.name for path in root.glob("*.libs/*")] + [
        path.name for path in root.glob("gpu_dmrg/.dylibs/*")
    ]
    errors.extend(
        f"bundles {name}" for name in bundled if "libmpi" in name or "libpmpi" in name
    )
    errors.extend(f"bundles {name}" for name in bundled if CUDA_BUNDLED.match(name))
    for abi, binary in sorted(cores.items()):
        names, rpaths = linked(binary)
        libmpi = LIBMPI[platform]
        if abi in libmpi and libmpi[abi] not in names:
            errors.append(f"{binary.name} doesn't link {libmpi[abi]}: {names}")
        errors.extend(
            f"{binary.name} links {other}"
            for family, other in libmpi.items()
            if family != abi and other in names
        )
        cuda = [name for name in names if name.startswith(CUDA_NEEDED)]
        if variant == "cpu":
            errors.extend(f"{binary.name}, a CPU wheel, links {name}" for name in cuda)
            continue
        if len(cuda) != len(CUDA_NEEDED):
            errors.append(
                f"{binary.name} links {cuda}, expected cuBLAS, cuSOLVER and cudart"
            )
        errors.extend(
            f"{binary.name} doesn't search {rpath}: {rpaths}"
            for rpath in CUDA_RPATHS[variant]
            if rpath not in rpaths
        )
    return errors


def main() -> int:
    """Audit the wheels given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--abis", required=True, help="comma-separated MPI ABI families"
    )
    parser.add_argument("--variant", default="cpu", choices=["cpu", *CUDA_RPATHS])
    parser.add_argument("wheels", nargs="+", type=Path)
    args = parser.parse_args()
    status = 0
    for wheel in args.wheels:
        with tempfile.TemporaryDirectory() as scratch:
            with zipfile.ZipFile(wheel) as archive:
                archive.extractall(scratch)
            errors = check(Path(scratch), args.abis.split(","), args.variant)
        for error in errors:
            print(f"{wheel.name}: {error}")
        print(f"{wheel.name}: {'FAILED' if errors else 'ok'}")
        status = status or bool(errors)
    return status


if __name__ == "__main__":
    sys.exit(main())
