"""Skip predicates shared by the gpu_dmrg_scf gates.

The engine is GPU-only by design, so every gate that actually solves must skip cleanly on
a machine with no card — the same discipline as the C++ `*_gpu` gates, which self-skip
rather than fail. `test_contract.py` needs neither a device nor a build and so uses none
of this.
"""

import ctypes
import unittest


def cuda_device_count():
    """Number of visible CUDA devices, without importing the extension or spawning anything.

    Driver API rather than `nvidia-smi`: it respects CUDA_VISIBLE_DEVICES and needs no
    subprocess. Any failure means "no usable device", which is the safe answer for a skip.
    """
    try:
        lib = ctypes.CDLL('libcuda.so.1')
    except OSError:
        return 0
    try:
        if lib.cuInit(0) != 0:
            return 0
        count = ctypes.c_int(0)
        if lib.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return 0
        return count.value
    except (AttributeError, OSError):
        return 0


def qops_importable():
    try:
        import _dmrg_qops  # noqa: F401
        return True
    except ImportError:
        return False


HAVE_CUDA = cuda_device_count() > 0
HAVE_QOPS = qops_importable()

requires_engine = unittest.skipUnless(
    HAVE_CUDA and HAVE_QOPS,
    'needs a CUDA device and an importable _dmrg_qops (GPU-only engine; the CPU path is '
    'not a valid stand-in — its energies differ)')
