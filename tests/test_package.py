from __future__ import annotations

import importlib.metadata

import gpu_dmrg as m


def test_version():
    assert importlib.metadata.version("gpu_dmrg") == m.__version__
