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

"""Audit a repaired wheel: its MPI variants, its engine, and how they find MPI and CUDA.

    python tools/cibw/check_wheel.py --abis mpich,openmpi --variant cu12 wheelhouse/*.whl

Checks that the wheel has one extension per MPI ABI family and no other, and the engine once
(libcompop, without MPI: it links no libmpi and uses no MPI symbol); that each extension links
the engine, finds it in its own directory, and finds every symbol of the engine it uses among
those the engine exports (COMPOP_API); that each extension links its family's libmpi and not the
other's, and the wheel bundles none; for a CUDA wheel, that the engine links cuBLAS, cuSOLVER
and the CUDA runtime, the wheel bundles none of the CUDA libraries, and whatever links them
searches NVIDIA's wheels for them; and that every library the wheel bundles has its license
texts in the wheel. Reads the binaries with readelf and nm on Linux, and otool and nm on macOS.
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
# The libraries that auditwheel and delocate bundle, and the files of LICENSES/ that must ship
# with each. A library that isn't here fails the check: add it, its license text and its entry
# in NOTICE.
BUNDLED_LICENSES = {
    re.compile(r"libopenblas"): ("OpenBLAS.txt", "LAPACK.txt"),
    re.compile(r"lib(gfortran|gomp|gcc_s)[-.]"): (
        "GPL-3.0.txt",
        "GCC-exception-3.1.txt",
    ),
    re.compile(r"libquadmath[-.]"): ("LGPL-2.1.txt",),
    re.compile(r"libomp\."): ("LLVM-OpenMP.txt",),
}
ENGINE = {"linux": "libcompop.so", "darwin": "libcompop.dylib"}
# MPI's functions and their profiling and extension names; macOS adds a leading underscore
MPI_SYMBOL = re.compile(r"_?P?MPIX?_")
# where an extension finds the engine: its own directory
MODULE_DIR = {"linux": "$ORIGIN", "darwin": "@loader_path"}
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


def dynamic_symbols(binary: Path, *, undefined: bool) -> set[str]:
    """Return the dynamic symbols that ``binary`` uses or exports.

    Args:
        binary: An extension module or the engine.
        undefined: The symbols it uses from other libraries, instead of those it exports.

    Returns:
        The mangled names, without their version.
    """
    if sys.platform == "darwin":
        flags = ["-u"] if undefined else ["-g", "-U"]
    else:
        flags = ["-D", "--undefined-only" if undefined else "--defined-only"]
    return {
        line.split()[-1].split("@")[0]
        for line in _run("nm", *flags, str(binary)).splitlines()
        if line.strip()
    }


def engine_symbols(binary: Path, *, undefined: bool) -> set[str]:
    """Return the dynamic symbols of the engine's namespace that ``binary`` uses or exports.

    Args:
        binary: An extension module or the engine.
        undefined: The symbols it uses from other libraries, instead of those it exports.

    Returns:
        The mangled names that name the namespace compop.
    """
    return {
        name
        for name in dynamic_symbols(binary, undefined=undefined)
        if "6compop" in name
    }


def check_cuda(binary: Path, variant: str, *, engine: bool) -> list[str]:
    """Return what is wrong with how ``binary`` links the CUDA libraries.

    Args:
        binary: An extension module or the engine.
        variant: cpu, cu12 or cu13.
        engine: ``binary`` is the engine, which must link them in a CUDA wheel.

    Returns:
        A message per problem, empty when there is none.
    """
    names, rpaths = linked(binary)
    cuda = [name for name in names if name.startswith(CUDA_NEEDED)]
    if variant == "cpu":
        return [f"{binary.name}, in a CPU wheel, links {name}" for name in cuda]
    errors = []
    if engine and len(cuda) != len(CUDA_NEEDED):
        errors.append(
            f"{binary.name} links {cuda}, expected cuBLAS, cuSOLVER and cudart"
        )
    if cuda:
        errors.extend(
            f"{binary.name} doesn't search {rpath}: {rpaths}"
            for rpath in CUDA_RPATHS[variant]
            if rpath not in rpaths
        )
    return errors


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
    package = root / "exa_dmrg"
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
        path.name for path in root.glob("exa_dmrg/.dylibs/*")
    ]
    forbidden = [
        name
        for name in bundled
        if "libmpi" in name or "libpmpi" in name or CUDA_BUNDLED.match(name)
    ]
    errors.extend(f"bundles {name}" for name in forbidden)
    licenses = {path.name for path in root.glob("*.dist-info/licenses/LICENSES/*")}
    for name in sorted(set(bundled) - set(forbidden)):
        files = next(
            (
                files
                for pattern, files in BUNDLED_LICENSES.items()
                if pattern.match(name)
            ),
            None,
        )
        if files is None:
            errors.append(f"bundles {name}, which isn't in BUNDLED_LICENSES")
            continue
        errors.extend(
            f"bundles {name} without LICENSES/{file}"
            for file in files
            if file not in licenses
        )
    libmpi = LIBMPI[platform]
    engine = package / ENGINE[platform]
    exported: set[str] = set()
    if engine.is_file():
        names, _ = linked(engine)
        errors.extend(
            f"{engine.name} links {name}, but the engine has no MPI"
            for name in names
            if "libmpi" in name or "libpmpi" in name
        )
        errors.extend(
            f"{engine.name} uses {symbol}, but the engine has no MPI"
            for symbol in sorted(dynamic_symbols(engine, undefined=True))
            if MPI_SYMBOL.match(symbol)
        )
        errors.extend(check_cuda(engine, variant, engine=True))
        exported = engine_symbols(engine, undefined=False)
    else:
        errors.append(f"the wheel has no {ENGINE[platform]} in exa_dmrg/")
    for abi, binary in sorted(cores.items()):
        names, rpaths = linked(binary)
        if abi in libmpi and libmpi[abi] not in names:
            errors.append(f"{binary.name} doesn't link {libmpi[abi]}: {names}")
        errors.extend(
            f"{binary.name} links {other}"
            for family, other in libmpi.items()
            if family != abi and other in names
        )
        if ENGINE[platform] not in names:
            errors.append(f"{binary.name} doesn't link {ENGINE[platform]}: {names}")
        if MODULE_DIR[platform] not in rpaths:
            errors.append(
                f"{binary.name} doesn't search {MODULE_DIR[platform]}: {rpaths}"
            )
        errors.extend(
            f"{binary.name} uses {symbol}, which {ENGINE[platform]} doesn't export: "
            "mark its declaration COMPOP_API"
            for symbol in sorted(engine_symbols(binary, undefined=True) - exported)
        )
        errors.extend(check_cuda(binary, variant, engine=False))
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
