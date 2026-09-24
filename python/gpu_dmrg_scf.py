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
_PROXY_NAMES = set(_EXPORTS) | {
    "_import_qops",
    "_normalize_integrals",
    "_requests_symmetry",
    "_resolve_comm",
    "_sibling_build_dir",
    "_sync_micro_",
    "_unpack_nelec",
    "cuda_device_count",
    "default_scratch_root",
    "device_pci_bus_id",
    "exchange_interaction_matrix",
    "fiedler_order",
    "launcher_size",
    "lib",
    "local_rank",
    "ordering_cost",
    "reorder_integrals",
    "spin_orbital_index",
}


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
        module = globals().get("_MODULE")
        if name in _PROXY_NAMES or (module is not None and hasattr(module, name)):
            setattr(_load(), name, value)
            return
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if name in {"_MODULE", "__class__", "__dict__"} or name.startswith("__"):
            super().__delattr__(name)
            return
        module = globals().get("_MODULE")
        if name in _PROXY_NAMES or (module is not None and hasattr(module, name)):
            delattr(_load(), name)
            return
        super().__delattr__(name)

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | set(dir(_load())))


sys.modules[__name__].__class__ = _Shim
