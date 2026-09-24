"""Compatibility shim: `gpu_dmrg_scf` is now `gpu_dmrg.scf`.

    import gpu_dmrg_scf                       # this module
    from gpu_dmrg import DMRGCI               # where it lives

The load is lazy so `import gpu_dmrg_scf` works before the optional PySCF extra is installed.
Attribute access and patching are proxied to `gpu_dmrg.scf`, so `gpu_dmrg_scf.X` stays the
same object tests patch with `mock.patch.object`.
"""

from __future__ import annotations

import importlib
import sys
import types

_EXPORTS = (
    "DMRGCASCI",
    "DMRGCI",
    "DMRGSCF",
    "analyze_convergence",
    "rdm_energy_residual",
    "spin_square",
    "sync_orbitals",
)
__all__ = list(_EXPORTS)


def _load() -> types.ModuleType:
    module = globals().get("_MODULE")
    if module is None:
        module = importlib.import_module("gpu_dmrg.scf")
        globals()["_MODULE"] = module
    return module


class _Shim(types.ModuleType):
    def __getattr__(self, name: str) -> object:
        return getattr(_load(), name)

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"_MODULE", "__class__", "__dict__"} or name.startswith("__"):
            super().__setattr__(name, value)
            return
        setattr(_load(), name, value)

    def __delattr__(self, name: str) -> None:
        if name in {"_MODULE", "__class__", "__dict__"} or name.startswith("__"):
            super().__delattr__(name)
            return
        delattr(_load(), name)

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | set(dir(_load())))


sys.modules[__name__].__class__ = _Shim
