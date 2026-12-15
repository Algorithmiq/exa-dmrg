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

"""Check that openblas-archive.sh builds in the manylinux_2_28 image that cibuildwheel pins.

The wheel jobs of build-dist.yml build in the image that their cibuildwheel action pins, and
openblas-archive.sh builds OpenBLAS in the image of its digests. Dependabot moves the action
without the digests: this reads the action's commit from build-dist.yml, the images that
cibuildwheel pins at that commit (resources/pinned_docker_images.cfg), and compares the digests.

Usage: check_manylinux_pin.py. Exits with 1, and an error for GitHub Actions, when they differ.
"""

from __future__ import annotations

import configparser
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "build-dist.yml"
SCRIPT = ROOT / "tools" / "cibw" / "openblas-archive.sh"
PINS_URL = (
    "https://raw.githubusercontent.com/pypa/cibuildwheel/{ref}"
    "/cibuildwheel/resources/pinned_docker_images.cfg"
)
ARCHS = ("x86_64", "aarch64")
DIGEST = r"sha256:[0-9a-f]{64}"


def action_ref(workflow: str) -> str:
    """Return the commit that the workflow's cibuildwheel actions are pinned to.

    Args:
        workflow: The text of build-dist.yml.

    Returns:
        The commit, the same for every use of the action.

    Raises:
        ValueError: If the workflow has no use of the action, or uses two commits.
    """
    refs = set(re.findall(r"uses:\s*pypa/cibuildwheel@([0-9a-f]{40})", workflow))
    if len(refs) != 1:
        msg = f"expected one commit of pypa/cibuildwheel in build-dist.yml, found {sorted(refs)}"
        raise ValueError(msg)
    return refs.pop()


def pinned_digests(cfg: str) -> dict[str, str]:
    """Return the digest of the manylinux_2_28 image of each architecture that cibuildwheel pins.

    Args:
        cfg: The text of cibuildwheel's pinned_docker_images.cfg.

    Returns:
        The digest by architecture, for the architectures of the wheels.
    """
    parser = configparser.ConfigParser(inline_comment_prefixes=("#",))
    parser.read_string(cfg)
    digests = {}
    for arch in ARCHS:
        match = re.search(DIGEST, parser.get(arch, "manylinux_2_28", fallback=""))
        if match:
            digests[arch] = match.group()
    return digests


def script_digests(script: str) -> dict[str, str]:
    """Return the digest that openblas-archive.sh uses on each architecture.

    Args:
        script: The text of openblas-archive.sh.

    Returns:
        The digest by architecture, from the script's `<arch>) digest=...` lines.
    """
    pattern = rf"^\s*({'|'.join(ARCHS)})\)\s*digest=({DIGEST})"
    return dict(re.findall(pattern, script, flags=re.MULTILINE))


def mismatches(pinned: dict[str, str], used: dict[str, str]) -> list[str]:
    """Return a line for each architecture whose digests differ or are missing.

    Args:
        pinned: The digests that cibuildwheel pins.
        used: The digests of openblas-archive.sh.

    Returns:
        The differences, empty when the digests agree.
    """
    return [
        f"{arch}: cibuildwheel pins {pinned.get(arch, 'nothing')}, "
        f"openblas-archive.sh uses {used.get(arch, 'nothing')}"
        for arch in ARCHS
        if arch not in pinned or pinned.get(arch) != used.get(arch)
    ]


def main() -> None:
    """Compare the digests of openblas-archive.sh with cibuildwheel's, and exit 1 if they differ."""
    ref = action_ref(WORKFLOW.read_text(encoding="utf-8"))
    # a fixed https URL of GitHub
    with urllib.request.urlopen(PINS_URL.format(ref=ref), timeout=30) as response:  # noqa: S310
        cfg = response.read().decode()
    problems = mismatches(
        pinned_digests(cfg), script_digests(SCRIPT.read_text(encoding="utf-8"))
    )
    for problem in problems:
        print(
            f"::error file=tools/cibw/openblas-archive.sh::{problem}: copy the digests of "
            f"cibuildwheel {ref[:12]}",
            file=sys.stderr,
        )
    if problems:
        sys.exit(1)
    print(
        f"openblas-archive.sh uses the manylinux_2_28 images of cibuildwheel {ref[:12]}"
    )


if __name__ == "__main__":
    main()
