"""Compatibility alias: re-exports ``gpu_dmrg.pyscf`` and the helpers it uses under one name."""

# ruff: noqa: F401
from __future__ import annotations

from pyscf import lib

from ._engine import _import_compop, _sibling_build_dir
from .analysis import analyze_convergence, rdm_energy_residual
from .launch import (
    ERI,
    H1e,
    _bcast_integrals,
    _c,
    _check_one_gpu_per_rank,
    _resolve_comm,
    cuda_device_count,
    device_pci_bus_id,
    launcher_size,
    local_rank,
)
from .pyscf.fcisolver import (
    DMRGCI,
    CASObject,
    Session,
    _normalize_integrals,
    _requests_symmetry,
    _unpack_nelec,
    default_scratch_root,
)
from .pyscf.guess import Guess, build_trial, looks_like_ci_guess
from .pyscf.shortcuts import DMRGCASCI, DMRGSCF, _install
from .pyscf.spin import _is_unrestricted, _spin_square_parts, spin_square
from .pyscf.sync import (
    _MIXED,
    _FinalizeSynced,
    _mixed,
    _rank0_steps,
    _RotateSynced,
    _solver_comm,
    _SpinSquareLogged,
    _sync_macro_,
    _sync_micro_,
    sync_orbitals,
)
from .reorder import (
    exchange_interaction_matrix,
    fiedler_order,
    invert_order,
    ordering_cost,
    reorder_integrals,
    spin_orbital_index,
)
from .state.mps import Mps

__all__ = [
    "DMRGCASCI",
    "DMRGCI",
    "DMRGSCF",
    "analyze_convergence",
    "rdm_energy_residual",
    "spin_square",
    "sync_orbitals",
]
