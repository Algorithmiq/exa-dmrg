from __future__ import annotations

import importlib.metadata

import gpu_dmrg as m


def test_version():
    # the distribution that installed gpu_dmrg: gpu-dmrg, or a CUDA wheel (gpu-dmrg-cu12, ...)
    (distribution,) = importlib.metadata.packages_distributions()["gpu_dmrg"]
    assert importlib.metadata.version(distribution) == m.__version__
