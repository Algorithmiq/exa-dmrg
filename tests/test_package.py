from __future__ import annotations

import importlib.metadata

import gpu_dmrg as m


def test_version():
    # the distribution that installed gpu_dmrg: gpu-dmrg, or a CUDA wheel. Looked up by name:
    # packages_distributions() reads the installed files, and an editable install lists none
    versions = []
    for name in ("gpu-dmrg", "gpu-dmrg-cu12", "gpu-dmrg-cu13"):
        try:
            versions.append(importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            continue
    assert versions == [m.__version__]
