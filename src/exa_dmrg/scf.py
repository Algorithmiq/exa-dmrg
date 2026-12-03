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

"""Compatibility alias: re-exports ``exa_dmrg.pyscf`` and the helpers it uses under one name."""

# ruff: noqa: F401
from __future__ import annotations

from pyscf import lib

from ._engine import _import_compop
from .analysis import analyze_convergence, rdm_energy_residual
from .launch import ERI, H1e, _c, _resolve_comm, launcher_size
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
from .pyscf.shortcuts import DMRGCASCI, DMRGSCF, _install, enable_internal_rotation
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
from .reorder import invert_order, ordering_cost, reorder_integrals
from .state.mps import Mps

__all__ = [
    "DMRGCASCI",
    "DMRGCI",
    "DMRGSCF",
    "analyze_convergence",
    "enable_internal_rotation",
    "rdm_energy_residual",
    "spin_square",
    "sync_orbitals",
]
